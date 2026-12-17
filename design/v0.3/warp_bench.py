"""Isolated BF16 CUDA feasibility experiment, outside Raster dispatch."""
import argparse
from contextlib import contextmanager
import ctypes as ct
import json
from pathlib import Path

from cuda.bindings import driver as cu, nvrtc
import numpy as np
import torch
from safetensors import safe_open

from contraction_bench import blas_kernel


def checked(result):
    status, *values = result
    if status:
        raise RuntimeError(status)
    if values:
        return values[0]


def admit(w, x, rows, warps, unroll):
    if any(t.ndim != 2 or t.dtype != torch.bfloat16 or not t.is_cuda
           or not t.is_contiguous() or t.data_ptr() % 16
           or t.device.index != torch.cuda.current_device() for t in (w, x)):
        raise ValueError("Expected aligned, contiguous BF16 matrices on the current GPU")
    m, k = w.shape
    n = x.size(0)
    if (rows not in (16, 32, 64) or warps not in (2, 4, 8, 16)
            or unroll not in (1, 2, 4) or rows * n * warps * 4 > 49152
            or not m or m % rows or not k or k % 32 or k != x.size(1)
            or n not in (8, 16, 24, 32) or max(m*k, n*k, m*n) >= 2**31):
        raise ValueError("Unsupported tile, shape, index range or shared memory footprint")


@contextmanager
def kernel(w, x, rows, warps, unroll):
    admit(w, x, rows, warps, unroll)
    m, k = w.shape
    n = x.size(0)
    major, minor = torch.cuda.get_device_capability()
    if major < 8:
        raise ValueError("BF16 MMA requires SM80 or later")
    defines = dict(ROWS=rows, K=k, N=n, WARPS=warps, UNROLL=unroll)
    options = [f"-arch=sm_{major}{minor}".encode()]
    options.extend(f"-D{name}={v}".encode() for name, v in defines.items())
    source = Path(__file__).with_name("warp_dot.cu").read_bytes()
    p = checked(nvrtc.nvrtcCreateProgram(source, b"warp_dot.cu", 0, [], []))
    try:
        checked(nvrtc.nvrtcCompileProgram(p, len(options), options))
        image = bytes(checked(nvrtc.nvrtcGetCUBINSize(p)))
        checked(nvrtc.nvrtcGetCUBIN(p, image))
    finally:
        checked(nvrtc.nvrtcDestroyProgram(p))

    module = checked(cu.cuModuleLoadData(image))
    try:
        fn = checked(cu.cuModuleGetFunction(module, b"warp_dot"))
        attrs = cu.CUfunction_attribute

        def attribute(name):
            return checked(cu.cuFuncGetAttribute(getattr(attrs, "CU_FUNC_ATTRIBUTE_" + name), fn))

        stats = {k: attribute(k) for k in ("NUM_REGS", "LOCAL_SIZE_BYTES", "SHARED_SIZE_BYTES")}
        y = torch.empty((m, n), device="cuda", dtype=torch.float32)
        args = ((w.data_ptr(), x.data_ptr(), y.data_ptr()), (ct.c_void_p,) * 3)
        stream = cu.CUstream(torch.cuda.current_stream().cuda_stream)

        def launch():
            checked(cu.cuLaunchKernel(fn, m//rows, 1, 1, warps*32, 1, 1, 0, stream, args, 0))

        yield launch, y, stats
    finally:
        torch.cuda.synchronize()
        checked(cu.cuModuleUnload(module))


def measure(calls):
    # Capture both launch paths on the same stream to amortize Python gaps.
    graphs = []
    for call in calls:
        for _ in range(8):
            call()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            for _ in range(16):
                call()
        graphs.append(graph)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    times = [[], []]
    for i in range(33):
        for j in (i % 2, 1 - i % 2):
            events[0].record()
            graphs[j].replay()
            events[1].record()
            events[1].synchronize()
            times[j].append(events[0].elapsed_time(events[1]) * 1000 / 16)
    for g in graphs:
        g.reset()
    return [float(np.median(t[2:])) for t in times]


def compare(weights, batches, lib, sweep):
    if weights.ndim != 2 or weights.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 weights")
    w = weights.cuda().contiguous()
    m, k = w.shape
    for n in batches:
        x = torch.randint(-16, 17, (n, k), generator=torch.Generator().manual_seed(n))
        x = (x / 16).bfloat16()
        # CPU FP64 independent of both GPU implementations.
        ref = (weights.double() @ x.double().T).numpy()
        if not np.isfinite(ref).all():
            raise ValueError("Nonfinite reference")
        b = x.cuda()
        configs = [(16, 4, 2)]
        if sweep:
            configs += [(16, 4, 1), (16, 4, 4), (16, 8, 2), (32, 4, 2)]
        for cfg in configs:
            with kernel(w, b, *cfg) as (launch, y, stats):
                # Swap operands for the same physical row-major [M,N] result.
                blas, transposed = blas_kernel(lib, b, w)
                other = transposed.T
                us, blas_us = measure([launch, blas])
                errors = []
                for actual in (y, other):
                    a = actual.cpu().numpy()
                    np.testing.assert_allclose(a, ref, atol=1e-4, rtol=1e-4)
                    errors.append(float(np.max(np.abs(a - ref))))
                print(json.dumps(dict(shape=[m, k, n], config=cfg, us=us, blas_us=blas_us,
                                      errors=errors, **stats)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("tensor")
    parser.add_argument("--batches", nargs="+", type=int, default=[8, 16, 32])
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--cublas", default="libcublas.so.13")
    args = parser.parse_args()
    with safe_open(args.checkpoint, framework="pt") as f:
        weights = f.get_tensor(args.tensor)
    with torch.cuda.stream(torch.cuda.Stream()):
        compare(weights, args.batches, ct.CDLL(args.cublas), args.sweep)
