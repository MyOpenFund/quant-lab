"""Generate the fixed-b critical-value table of the Newey-West (Bartlett) t-ratio of a mean.

Lazarus, Lewis, Stock and Watson (2018) recommend Newey-West with S = 1.3 T^(1/2) and fixed-b critical values
(Kiefer and Vogelsang 2002, 2005) but give no closed form for them. This script tabulates the fixed-b null
distribution by simulation [OURS]: the finite-sample t = mean / sqrt(LRV / n) on i.i.d. N(0, 1) series of
length n, with the Bartlett LRV of LLSW eq. (6), weights 1 - j/S for j = 1..S-1 and S = round(b n). The
autocovariances of each draw are computed once by FFT and reused for every b.

Usage: python tools/fixed_b_bartlett.py --out src/quant_lab/stats/data/fixed_b_bartlett.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

N = 2000
DRAWS = 200_000
SEED = 20261221
BATCH = 4000
B_GRID = [round(0.005 * i, 3) for i in range(1, 101)]
ALPHAS = [0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1, 0.075, 0.05, 0.04, 0.03, 0.025, 0.02, 0.015, 0.01, 0.0075, 0.005,
          0.0025, 0.001]  # fmt: skip


def _abs_t(rng: np.random.Generator, draws: int) -> np.ndarray:
    """|t| for every b of the grid: an array draws x len(B_GRID)."""
    x = rng.standard_normal((draws, N))
    mean = x.mean(axis=1)
    d = x - mean[:, None]
    f = np.fft.rfft(d, n=2 * N, axis=1)
    gamma = np.fft.irfft(f * np.conj(f), n=2 * N, axis=1)[:, :N] / N  # gamma_j, j = 0..N-1
    out = np.empty((draws, len(B_GRID)))
    for k, b in enumerate(B_GRID):
        S = round(b * N)
        j = np.arange(1, S)
        lrv = gamma[:, 0] + 2.0 * gamma[:, 1:S] @ (1.0 - j / S)
        out[:, k] = np.abs(mean) / np.sqrt(lrv / N)
    return out


def build() -> dict:
    rng = np.random.default_rng(SEED)
    parts = [_abs_t(rng, BATCH) for _ in range(DRAWS // BATCH)]
    t = np.concatenate(parts)
    quantiles = [[float(np.quantile(t[:, k], 1.0 - a)) for a in ALPHAS] for k in range(len(B_GRID))]
    source = Path(__file__).read_bytes()
    blob = hashlib.sha1(b"blob %d\0" % len(source) + source).hexdigest()
    return {
        "meta": {
            "kernel": "bartlett, weights 1 - j/S for j < S (LLSW 2018 eq. (6))",
            "statistic": "two-sided |t| of a mean, i.i.d. N(0, 1), S = round(b n)",
            "n": N,
            "draws": DRAWS,
            "seed": SEED,
            "generator": "tools/fixed_b_bartlett.py",
            "generator_blob": blob,
        },
        "b": B_GRID,
        "alphas": ALPHAS,
        "quantiles": [[round(q, 6) for q in row] for row in quantiles],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(build(), indent=1) + "\n")


if __name__ == "__main__":
    main()
