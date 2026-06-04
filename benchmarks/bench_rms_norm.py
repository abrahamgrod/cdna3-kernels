#!/usr/bin/env python3
"""Benchmark: Fused RMSNorm vs PyTorch implementation."""

import torch
import time
import statistics


class PyTorchRMSNorm(torch.nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x):
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        return x / rms * self.weight


def benchmark(fn, warmup=10, iters=100):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    times = []
    for _ in range(iters):
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)

    return {
        "median_ms": round(statistics.median(times), 4),
        "mean_ms": round(statistics.mean(times), 4),
        "std_ms": round(statistics.stdev(times), 4),
        "min_ms": round(min(times), 4),
    }


def main():
    device = "cuda"
    dtype = torch.float16

    configs = [
        (1, 4096),
        (1, 8192),
        (4, 4096),
        (4, 8192),
        (16, 4096),
    ]

    print("Fused RMSNorm + Residual Benchmark")
    print("=" * 50)

    for batch, hidden in configs:
        x = torch.randn(batch, hidden, dtype=dtype, device=device)
        residual = torch.randn_like(x)
        norm = PyTorchRMSNorm(hidden).to(device=device, dtype=dtype)

        def pytorch_fn():
            out = norm(x)
            return out + residual

        result = benchmark(pytorch_fn)
        print(f"\nBatch={batch}, Hidden={hidden}")
        print(f"  PyTorch RMSNorm: {result['median_ms']:.4f} ms")
        # TODO: Compare with HIP kernel when compiled


if __name__ == "__main__":
    main()
