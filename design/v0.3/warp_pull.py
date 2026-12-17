"""Resident projection and seeded pullbacks, with a fixed device allocation per port."""
import argparse
from contextlib import ExitStack
import json

import torch
from safetensors import safe_open

from warp_bench import generate, kernel, measure


def exercise(w, batches):
    m, k = w.shape
    artifacts = generate(m, k, batches, pull=True)
    for n in batches:
        x = torch.empty(n, k, device="cuda", dtype=torch.bfloat16)
        seed = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
        ports = {"0": x, "1": w, "seed": seed}
        pairs = {"forward": (w, x.T), "dx": (seed.T, w), "dw": (seed, x)}
        with ExitStack() as stack:
            calls = {}
            for key, label in [(n, "forward"), ((n, "0"), "dx"), ((n, "1"), "dw")]:
                artifact = artifacts[key]
                args = [ports[p] for p in artifact.ports]
                launch, result, stats = stack.enter_context(kernel(*args, artifact=artifact))
                calls[label] = (launch, result, artifact.route, stats)
            # Reuse the exact same addresses with different data. The seed is
            # explicit BF16, independent of the FP32 result of the projection.
            for _ in range(2):
                x.random_(-16, 17).mul_(1/16)
                seed.random_(-16, 17).mul_(1/16)
                for launch, *_ in calls.values():
                    launch()
                for label, (_, result, _, _) in calls.items():
                    a, b = pairs[label]
                    torch.testing.assert_close(result.double(), a.double() @ b.double(),
                                               atol=1e-4, rtol=1e-4)
            for label, (launch, result, route, stats) in calls.items():
                a, b = pairs[label]
                ref = torch.empty_like(result)

                def library():
                    torch.mm(a, b, out_dtype=torch.float32, out=ref)

                us, other = measure([launch, library])
                torch.testing.assert_close(ref, result, atol=1e-4, rtol=1e-4)
                print(json.dumps(dict(shape=[m, k, n], operation=label, route=route,
                                      us=us, torch_us=other, **stats)), flush=True)
        try:
            launch()
        except RuntimeError as error:
            if "live stream scope" not in str(error):
                raise
        else:
            raise AssertionError("Expired kernel accepted a launch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", nargs=2, metavar=("FILE", "TENSOR"))
    parser.add_argument("--batches", nargs="+", type=int, default=[8, 32])
    args = parser.parse_args()
    torch.manual_seed(73)
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.weights:
            with safe_open(args.weights[0], framework="pt") as f:
                weights = f.get_tensor(args.weights[1]).cuda()
        else:
            weights = torch.randn(64, 96, dtype=torch.bfloat16, device="cuda")
        exercise(weights, args.batches)
