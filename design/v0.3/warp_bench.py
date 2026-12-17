"""Isolated BF16 CUDA feasibility experiment, outside Raster dispatch."""
import argparse
from contextlib import contextmanager
import ctypes as ct
import json
import subprocess
import tempfile
from pathlib import Path
from typing import NamedTuple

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


def buffers(w, x):
    if any(t.ndim != 2 or t.dtype != torch.bfloat16 or not t.is_cuda
           or not t.is_contiguous() or t.data_ptr() % 16
           or t.device.index != torch.cuda.current_device() for t in (w, x)):
        raise ValueError("Expected aligned, contiguous BF16 matrices on the current GPU")


def admit(w, x, rows, warps, unroll):
    buffers(w, x)
    m, k = w.shape
    n = x.size(0)
    if (rows not in (16, 32, 64) or warps not in (2, 4, 8, 16)
            or unroll not in (1, 2, 4) or rows * n * warps * 4 > 49152
            or not m or m % rows or not k or k % 32 or k != x.size(1)
            or n not in (8, 16, 24, 32) or max(m*k, n*k, m*n) >= 2**31):
        raise ValueError("Unsupported tile, shape, index range or shared memory footprint")


class Artifact(NamedTuple):
    body: bytes
    launch: tuple
    shape: tuple
    transpose: tuple
    ports: tuple
    route: str


def read_artifact(path, stem):
    fields = (path / f"{stem}.launch").read_text().split()
    numbers = tuple(map(int, fields[:8]))
    return Artifact((path / f"{stem}.cu").read_bytes(), numbers[:3], numbers[3:6],
                    numbers[6:], tuple(fields[8:10]), fields[10])


def generate(m, k, batches, pull=False):
    device = torch.cuda.current_device()
    major, minor = torch.cuda.get_device_capability()

    def limit(key):
        attr = getattr(cu.CUdevice_attribute, "CU_DEVICE_ATTRIBUTE_" + key)
        return checked(cu.cuDeviceGetAttribute(attr, device))

    limits = [10 * major + minor, limit("WARP_SIZE"), limit("MAX_THREADS_PER_BLOCK"),
              limit("MAX_SHARED_MEMORY_PER_BLOCK"), limit("MAX_GRID_DIM_X")]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)
        subprocess.run([Path(__file__).resolve().with_name("emit-contractions"), "--cuda", folder,
                        *(["--pull"] if pull else []), *map(str, [m, k, *limits, *batches])],
                       check=True)
        results = {n: read_artifact(path, n) for n in batches}
        if any(a.ports != ("1", "0") or a.shape != (m, n, k) for n, a in results.items()):
            raise ValueError("Unexpected projection ABI")
        if pull:
            for n in batches:
                for port in ("0", "1"):
                    results[n, port] = read_artifact(path, f"{n}-d{port}")
        return results


@contextmanager
def kernel(w, x, rows=None, warps=None, unroll=None, *, artifact=None):
    buffers(w, x)
    m, k = w.shape
    n = x.size(0)
    major, minor = torch.cuda.get_device_capability()
    if major < 8:
        raise ValueError("BF16 MMA requires SM80 or later")
    options = [f"-arch=sm_{major}{minor}".encode()]
    if artifact is None:
        admit(w, x, rows, warps, unroll)
        defines = dict(ROWS=rows, K=k, N=n, WARPS=warps, UNROLL=unroll)
        options.extend(f"-D{name}={v}".encode() for name, v in defines.items())
        body = Path(__file__).with_name("warp_dot.cu").read_bytes()
        blocks, threads, shared = m // rows, warps * 32, rows * n * warps * 4
    else:
        m, n, k = artifact.shape
        blocks, threads, shared = artifact.launch
        body = artifact.body
        if any(t.shape != ((k, rows) if transposed else (rows, k))
               for t, rows, transposed in zip((w, x), (m, n), artifact.transpose, strict=True)):
            raise ValueError("Mismatched compiled shape")
    source = Path(__file__).with_name("mma.cuh").read_bytes() + body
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
        if stats["SHARED_SIZE_BYTES"] > shared or threads > attribute("MAX_THREADS_PER_BLOCK"):
            raise ValueError("Compiled resources exceed plan or kernel limit")
        y = torch.empty((m, n), device="cuda", dtype=torch.float32)
        args = ((w.data_ptr(), x.data_ptr(), y.data_ptr()), (ct.c_void_p,) * 3)
        owner = torch.cuda.current_stream()
        stream = cu.CUstream(owner.cuda_stream)
        active = True

        def launch():
            if not active or torch.cuda.current_stream() != owner:
                raise RuntimeError("CUDA launch outside its live stream scope")
            checked(cu.cuLaunchKernel(fn, blocks, 1, 1, threads, 1, 1, 0, stream, args, 0))

        yield launch, y, stats
    finally:
        active = False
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


def compare(weights, batches, lib, sweep, generated):
    if weights.ndim != 2 or weights.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 weights")
    w = weights.cuda().contiguous()
    m, k = w.shape
    artifacts = generate(m, k, batches) if generated else {}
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
        if generated:
            configs.append(())
        for cfg in configs:
            with kernel(w, b, *cfg, artifact=None if cfg else artifacts[n]) as (launch, y, stats):
                # Swap operands for the same physical row-major [M,N] result.
                blas, transposed = blas_kernel(lib, b, w)
                other = transposed.T
                us, blas_us = measure([launch, blas])
                errors = []
                for actual in (y, other):
                    a = actual.cpu().numpy()
                    np.testing.assert_allclose(a, ref, atol=1e-4, rtol=1e-4)
                    errors.append(float(np.max(np.abs(a - ref))))
                if cfg == (16, 4, 2):
                    baseline = y.cpu().numpy()
                if not cfg and artifacts[n].launch[:2] == (m // 16, 128) and artifacts[n].route == "mma":
                    np.testing.assert_array_equal(baseline.view("u4"), y.cpu().numpy().view("u4"))
                print(json.dumps(dict(shape=[m, k, n], config=cfg or "generated", us=us, blas_us=blas_us,
                                      errors=errors, **stats)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("tensor")
    parser.add_argument("--batches", nargs="+", type=int, default=[8, 16, 32])
    parser.add_argument("--generated", action="store_true")
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--cublas", default="libcublas.so.13")
    args = parser.parse_args()
    with safe_open(args.checkpoint, framework="pt") as f:
        weights = f.get_tensor(args.tensor)
    with torch.cuda.stream(torch.cuda.Stream()):
        compare(weights, args.batches, ct.CDLL(args.cublas), args.sweep, args.generated)
