"""Device-event comparison on one NVIDIA GPU. See downstream.md."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
import torch
from safetensors import safe_open


def blas_kernel(lib, w, b):
    """BF16 contiguous CUDA operands [M,K], [N,K], FP32 output [M,N]."""
    if any(t.ndim != 2 or t.dtype != torch.bfloat16 or not t.is_cuda
           or t.device.index != torch.cuda.current_device() or not t.is_contiguous()
           for t in (w, b)) or w.shape[1] != b.shape[1]:
        raise ValueError("Incompatible BF16 matrices")
    m, k = w.shape
    n = b.shape[0]
    y = torch.empty((n, m), device="cuda", dtype=torch.float32)
    one, zero = ct.c_float(1), ct.c_float(0)
    ptr = ct.c_void_p
    handle = ptr(torch.cuda.current_blas_handle())
    gemm = lib.cublasGemmEx
    gemm.restype = ct.c_int

    def run():
        status = gemm(handle, 1, 0, m, n, k, ct.byref(one),
                      ptr(w.data_ptr()), 14, k, ptr(b.data_ptr()), 14, k,
                      ct.byref(zero), ptr(y.data_ptr()), 0, m, 68, -1)
        if status:
            raise RuntimeError(f"cublasGemmEx status {status}")

    return run, y.T


def blas_call(lib, weights, x):
    run, result = blas_kernel(lib, weights.cuda().contiguous(),
                              torch.from_numpy(x.T.copy()).cuda().bfloat16())
    for _ in range(8):
        run()
    times = []
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for _ in range(31):
        start.record()
        run()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000)
    return result.cpu().numpy(), float(np.median(times))


def bench(weights, directory, lib, batches):
    import pyopencl as cl

    m, k = weights.shape
    device = next(d for p in cl.get_platforms() for d in p.get_devices()
                  if d.name == torch.cuda.get_device_name(0))
    ctx = cl.Context([device])
    queue = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)
    flags = cl.mem_flags
    upload = lambda arr: cl.Buffer(ctx, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=arr)
    raw = weights.view(torch.uint16).numpy()
    dense = weights.float().numpy()
    print(json.dumps(dict(device=device.name, shape=[m, k], driver=device.driver_version)))
    kernels = {}
    for path in sorted(directory.glob("[0-9]*.cl"), key=lambda f: int(f.stem)):
        tile = int(path.stem)
        kernel = cl.Program(ctx, path.read_text()).build().joint_step
        start = time.perf_counter()
        packed = raw.reshape(-1, tile, k).transpose(0, 2, 1).copy() if tile > 1 else raw
        pack_ms = (time.perf_counter() - start) * 1000
        kernels[tile] = kernel, upload(packed)
        print(json.dumps(dict(tile=tile, pack_ms=pack_ms)))
    for n in batches:
        # Dyadic activations are exactly representable by both input types.
        x = np.random.default_rng(n).integers(-16, 17, size=(k, n)).astype(np.float32) / 16
        ref = np.empty((m, n), dtype=np.float32)
        for lane in range(n):
            terms = dense * x[:, lane]
            np.cumsum(terms, axis=1, out=terms)
            ref[:, lane] = terms[:, -1]
        output = np.empty_like(ref)
        src, dst = upload(x), cl.Buffer(ctx, flags.WRITE_ONLY, output.nbytes)
        timings = {}
        for tile, (fn, matrix) in kernels.items():
            size = ((m*n + 63)//64*64,)
            times = []
            for _ in range(39):
                event = fn(queue, size, (64,), src, matrix, dst, np.int32(1), np.int32(m*n))
                event.wait()
                times.append((event.profile.end - event.profile.start) / 1000)
            cl.enqueue_copy(queue, output, dst).wait()
            np.testing.assert_array_equal(output.view('u4'), ref.view('u4'))
            timings[tile] = float(np.median(times[8:]))
        unordered = {}
        transposed = upload(x.T.copy())
        for label in ("tree", "stripe", "tile"):
            tree = directory / f"{label}-{n}.cl"
            if not tree.exists():
                continue
            groups, width = map(int, tree.with_suffix(".launch").read_text().split())
            bound = groups * width
            fn = cl.Program(ctx, tree.read_text()).build().joint_step
            times = []
            for _ in range(39):
                event = fn(queue, (bound,), (width,), transposed, kernels[1][1], dst,
                           np.int32(1), np.int32(bound))
                event.wait()
                times.append((event.profile.end - event.profile.start) / 1000)
            cl.enqueue_copy(queue, output, dst).wait()
            np.testing.assert_allclose(output, ref, atol=1e-4, rtol=1e-4)
            if label == "stripe":
                stripe = output.copy()
            elif label == "tile":
                np.testing.assert_array_equal(output.view("u4"), stripe.view("u4"))
            unordered[label + "_us"] = float(np.median(times[8:]))
            unordered[label + "_error"] = float(np.max(np.abs(output - ref)))
        result, cuda_us = blas_call(lib, weights, x)
        err = np.max(np.abs(result - ref))
        np.testing.assert_allclose(result, ref, atol=1e-4, rtol=1e-4)
        print(json.dumps(dict(batch=n, raster_us=timings, cublas_us=cuda_us,
                              cublas_error=float(err), **unordered)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("tensor")
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 3, 8, 32])
    parser.add_argument("--cublas", default="libcublas.so.13")
    args = parser.parse_args()
    with safe_open(args.checkpoint, framework="pt") as file:
        w = file.get_tensor(args.tensor)
    if w.ndim != 2 or w.dtype != torch.bfloat16:
        raise ValueError("Expected a BF16 matrix")
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([Path(__file__).resolve().with_name("emit-contractions"),
                        tmp, *map(str, w.shape), *map(str, args.batches)], check=True)
        bench(w, Path(tmp), ct.CDLL(args.cublas), args.batches)
