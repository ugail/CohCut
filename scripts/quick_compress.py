"""Minimal worked example: build the gradient-mode kernel of a small
circuit, apply the two exact reductions, compress to half the coordinates
and check whether a noise channel changes the selection.

Run from the repository root:  python scripts/quick_compress.py
Takes a few seconds on a laptop (six qubits, three layers).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from cohcut import (  # noqa: E402
    Brickwork, build_channel_suite, teacher_background, relative_phase_basis,
    gauge_null_basis, gauge_leakage, draw_thetas, haar_kernel,
    effective_dimension, greedy_compress, projector_distance,
)

n, L, r = 6, 3, 1
model = Brickwork(n, L, r)
beta = teacher_background(42, L, n)
thetas = draw_thetas(20, L, n, 0.05, 1)

# ---- the population kernel and the gauge reduction ----------------------
K, _ = haar_kernel(model, beta, thetas)             # exact Haar input average
A, gates = relative_phase_basis(model)              # one relative phase per gate
G, _ = gauge_null_basis(model)
K_rel = A.T @ K @ A
print(f"raw phases {L * n}, relative phases {A.shape[1]}, "
      f"gauge directions {G.shape[1]}")
print(f"gauge leakage ||G^T K G||_F / ||K||_F = {gauge_leakage(K, G):.1e}")

# ---- the light-cone reduction -------------------------------------------
cap = np.diag(K_rel)
live = cap > 1e-10 * cap.max()
ed = effective_dimension(K_rel)
print(f"live coordinates {int(live.sum())} of {len(cap)}, "
      f"rank {ed['rank']}, participation ratio {ed['d_pr']:.2f}")
for (ell, j), c, a in zip(gates, cap, live):
    print(f"  L{ell}:({j},{(j + 1) % n})  capacity {c:.3e}  "
          f"{'live' if a else 'dead'}")

# ---- the approximate reduction ------------------------------------------
n_keep = len(gates) // 2
for rule in ("equal", "weighted"):
    res = greedy_compress(K_rel, n_keep, merge_rule=rule)
    print(f"{rule:8s} rule, {n_keep} coordinates: retained "
          f"{100 * res['trace_kept'] / res['trace0']:.4f} % of the trace")

# ---- does a noise channel change the selection? -------------------------
channel = build_channel_suite(n)["inhom_dephase"]
K_noisy, _ = haar_kernel(model, beta, thetas, channel, 0.02)
U0 = greedy_compress(K_rel, n_keep)["U"]
U1 = greedy_compress(A.T @ K_noisy @ A, n_keep)["U"]
print(f"projector distance between the noisy and noiseless selections "
      f"under inhomogeneous dephasing: {projector_distance(U0, U1):.3f}")
