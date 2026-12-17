"""Device checks for the experimental BF16 primitive and a frozen-base adapter."""
import argparse

import torch
from safetensors import safe_open

from warp_bench import admit, generate, kernel


def candidate(w, x, generated):
    if generated:
        n = x.size(0)
        return kernel(w, x, artifact=generate(*w.shape, [n])[n])
    return kernel(w, x, 16, 4, 2)


def checks(generated):
    def matrix(m, k):
        return torch.randn(m, k, dtype=torch.bfloat16, device="cuda")

    torch.manual_seed(37)
    w, b = matrix(48, 160), matrix(24, 160)
    for left, right in [(w.float(), b), (w, b.float()), (w[:-1], b), (w, b[:7]),
                        (w, matrix(8, 128)), (matrix(16, 48), matrix(8, 48)),
                        (w, matrix(1, 1281).flatten()[1:].view(8, 160))]:
        try:
            admit(left, right, 16, 4, 2)
        except ValueError:
            continue
        raise AssertionError("Unsupported operands accepted")

    # Includes idle warps, an uneven split of K, and repeated launches.
    for m, k, n in [(16, 32, 8), (48, 160, 24), (256, 1056, 32)]:
        w, b = matrix(m, k), matrix(n, k)
        with candidate(w, b, generated) as (launch, y, _):
            for _ in range(2):
                b.normal_()
                launch()
                torch.testing.assert_close(y.double(), w.double() @ b.double().T,
                                           atol=1e-4, rtol=1e-4)


def adapter(generated, base, weight, path, left, right):
    with safe_open(base, framework="pt") as f:
        w = f.get_tensor(weight)
    with safe_open(path, framework="pt") as f:
        a, b = f.get_tensor(left), f.get_tensor(right)
    if (a.dtype != torch.float32 or b.dtype != torch.float32
            or a.size(1) != w.size(1) or b.shape != (w.size(0), a.size(0))):
        raise ValueError("Expected unit-scale FP32 adapter A[rank,K], B[M,rank]")
    x = (torch.randint(-16, 17, (32, w.size(1))) / 16).bfloat16()
    with candidate(w.cuda(), x.cuda(), generated) as (launch, y, _):
        launch()
        # Only the frozen projection uses the experimental kernel.
        aa, bb = a.cuda().requires_grad_(), b.cuda().requires_grad_()
        z = y + bb @ (aa @ x.cuda().float().T)
        da, db = torch.autograd.grad(0.5 * z.square().sum(), (aa, bb))
    xd = x.double().T
    hidden = a.double() @ xd
    ref = w.double() @ xd + b.double() @ hidden
    for actual, expected in [(z, ref), (da, (b.double().T @ ref) @ xd.T),
                             (db, ref @ hidden.T)]:
        torch.testing.assert_close(actual.detach().cpu().double(), expected, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated", action="store_true")
    parser.add_argument("--adapter", nargs=5, metavar=("BASE", "W", "FILE", "A", "B"))
    args = parser.parse_args()
    checks(args.generated)
    if args.adapter:
        adapter(args.generated, *args.adapter)
    print("Device checks passed")
