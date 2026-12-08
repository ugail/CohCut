"""Verify every headline number in the CohCut paper from the precomputed
tables in Results/.

Usage:  python verify_results.py
Needs only NumPy and pandas (requirements-verify.txt), runs in seconds,
and prints a PASS/FAIL line for every claim.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(__file__).parent / "Results"
checks = []


def check(name, ok, detail=""):
    ok = bool(ok)
    checks.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def spearman(a, b):
    return float(np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1])


# ------------------------------------------------------- Phase A self-tests
a = pd.read_csv(RES / "phaseA_selftests.csv")
check("Self-tests: every check passes", a["pass"].all(), f"{len(a)} checks")
grad = a[a.test.str.startswith("gradient_")]
check("Self-tests: adjoint gradients match the parameter-shift rule under "
      "every channel", len(grad) >= 10 and grad["value"].max() < 1e-12,
      f"max deviation {grad['value'].max():.1e}")

# ------------------------------------------------- Table 1, exact reductions
t1 = pd.read_csv(RES / "table1_reductions.csv").set_index("quantity")["value"]
check("Table 1: 32 raw phases, 16 gauge directions, 16 relative phases",
      t1["raw phases"] == 32 and t1["gauge directions (dim G)"] == 16
      and t1["relative phases (rank A)"] == 16)
leak = t1[[q for q in t1.index if q.startswith("gauge leakage")][0]]
check("Table 1: gauge leakage of the noiseless kernel at machine precision",
      leak < 1e-14, f"{leak:.1e}")
check("Table 1: 10 live and 6 dead coordinates, numerical rank 10",
      t1["live coordinates"] == 10 and t1["dead coordinates"] == 6
      and t1["numerical rank of the reduced population kernel"] == 10)
check("Table 1: participation ratio 3.18 (population), 2.03 (sample)",
      abs(t1["participation ratio, population kernel"] - 3.1834) < 5e-4
      and abs(t1["participation ratio, sample kernel"] - 2.0295) < 5e-4)
check("Table 1: sample-to-population kernel distance 0.92",
      abs(t1["relative Frobenius distance, sample to population kernel"]
          - 0.918) < 1e-3)

# ------------------------------------------------------- Table 2, retention
t2 = pd.read_csv(RES / "table2_retention.csv").set_index("coordinates")
check("Table 2: 8 coordinates retain 99.8747 / 99.8747 / 99.9890 %",
      np.allclose(t2.loc[8, ["topk_percent", "equal_weight_percent",
                             "weighted_percent"]].astype(float),
                  [99.8747, 99.8747, 99.9890], atol=5e-5))
check("Table 2: 4 coordinates retain 73.4857 / 87.2032 / 91.6787 %",
      np.allclose(t2.loc[4, ["topk_percent", "equal_weight_percent",
                             "weighted_percent"]].astype(float),
                  [73.4857, 87.2032, 91.6787], atol=5e-5))
check("Table 2: top-k and equal-weight selections coincide at 8 coordinates",
      bool(t2.loc[8, "topk_equals_equal_weight"]))

# ------------------------------------------------- gates that are exactly free
e = pd.read_csv(RES / "phaseE_eviction.csv")
free = e.groupby("channel")["exactly_free"].sum()
check("Eviction: six hopping gates are exactly free under every channel tested",
      (free == 6).all()
      and e[e.exactly_free]["output_change_on_removal"].abs().max() < 1e-12)

# ------------------------------------ noise dependence of the selection (Fig 3)
d = pd.read_csv(RES / "phaseD_compression_maps.csv")
pop = d[(d.family == "haar") & (d.kernel == "exact")]
eq, wt = pop[pop.rule == "equal"], pop[pop.rule == "weighted"]
check("Noise dependence: 80 comparisons (8 channels, 5 targets, 2 ratios)",
      len(eq) == 80 and eq.channel.nunique() == 8
      and eq.target.nunique() == 5 and eq.ratio.nunique() == 2)
check("Noise dependence: the equal-weight selection is unchanged in all 80",
      eq["d_pi_vs_noiseless"].max() == 0.0)
gain = -100 * wt["regret_noiseless_arch_on_noisy_kernel"]
check("Noise dependence: weighted-rule gain between -0.004 % and +0.020 % "
      "of the trace", abs(gain.min() + 0.004) < 5e-4
      and abs(gain.max() - 0.020) < 5e-4,
      f"{gain.min():+.4f} % to {gain.max():+.4f} %")
j = pd.read_csv(RES / "phaseJ_prior_width.csv")
jw = 100 * j[[c for c in j.columns if c.startswith("regret_weighted")]].abs().max().max()
je = j[[c for c in j.columns if c.startswith("dpi_equal")]].max().max()
check("Prior-width grid: equal-weight selection unchanged, weighted gain at "
      "most 0.026 %", je == 0.0 and abs(jw - 0.026) < 5e-4, f"{jw:.4f} %")

# --------------------------------------------------------- Table 3, benchmark
t3 = pd.read_csv(RES / "table3_risk.csv").set_index("n_train")
full, c8, g8 = "Full circuit", "8-coordinate circuit", "8-gate circuit"
check("Table 3: eight inputs 0.066513 / 0.052118 / 0.052557",
      np.allclose(t3.loc[8, [full, c8, g8]].astype(float),
                  [0.066513, 0.052118, 0.052557], atol=5e-7))
check("Table 3: twenty-four inputs 0.044944 / 0.044966 / 0.044881",
      np.allclose(t3.loc[24, [full, c8, g8]].astype(float),
                  [0.044944, 0.044966, 0.044881], atol=5e-7))
r8 = 100 * (t3.loc[8, [c8, g8]] - t3.loc[8, full]) / t3.loc[8, full]
r24 = 100 * (t3.loc[24, [c8, g8]] - t3.loc[24, full]) / t3.loc[24, full]
check("Table 3: eight inputs, compressed circuits 21.6 % and 21.0 % below "
      "the full circuit", abs(r8[c8] + 21.6) < 0.05 and abs(r8[g8] + 21.0) < 0.05,
      f"{r8[c8]:+.2f} %, {r8[g8]:+.2f} %")
spread = 100 * (t3.loc[24].max() - t3.loc[24].min()) / t3.loc[24, full]
check("Table 3: twenty-four inputs, the three means agree to within 0.2 %",
      abs(r24[c8] - 0.05) < 0.01 and abs(r24[g8] + 0.14) < 0.01 and spread < 0.2,
      f"{r24[c8]:+.3f} %, {r24[g8]:+.3f} %, spread {spread:.4f} %")

# ------------------------------------------------- benchmark diagnostics (L)
l1 = pd.read_csv(RES / "phaseL1_per_seed_risks.csv")
means = l1.groupby("variant")["pop_rel_noisy"].mean()
check("Per-seed risks reproduce the Table 3 means at twenty-four inputs",
      abs(means["full"] - t3.loc[24, full]) < 1e-9
      and abs(means["coordinate_reduced"] - t3.loc[24, c8]) < 1e-9
      and abs(means["gate_reduced"] - t3.loc[24, g8]) < 1e-9)
l2 = pd.read_csv(RES / "phaseL2_diagnostics.csv")
un = l2[l2.quantity == "untrained_risk_full"]["value"]
check("Untrained full-circuit risk between 0.18 and 0.21",
      round(un.min(), 2) == 0.18 and round(un.max(), 2) == 0.21,
      f"{un.min():.4f} to {un.max():.4f}")
q = l2.set_index("quantity")["value"]
check("Noisy full circuit at the teacher's parameters has risk 0.031",
      abs(q["risk_full_at_teacher_parameters_noisy"] - 0.030927) < 5e-7)
check("Closed form of the risk agrees with the direct evaluation",
      q["closed_form_abs_error"] < 1e-14
      and abs(q["teacher_population_variance"] - 7 / 144) < 1e-12,
      f"error {q['closed_form_abs_error']:.1e}")

# ------------------------------------------------------- replication set (G)
p = pd.read_csv(RES / "phaseG_pairlevel.csv")
p = p[p.teacher_seed == -1].set_index(["channel", "op", "ratio", "comparison"])
r = p.loc[("dephase", "mild", 0.5, "aware - full")]
check("Pair level, mild dephasing: -0.0048 with interval -0.0139 to +0.0003",
      r.n_pairs == 6 and abs(r.pair_mean_diff + 0.0048) < 5e-5
      and abs(r.interval_lo + 0.0139) < 5e-5 and abs(r.interval_hi - 0.0003) < 5e-5)
r = p.loc[("inhom_dephase", "strong", 0.5, "aware - full")]
check("Pair level, strong inhomogeneous dephasing: -0.0023 with interval "
      "-0.0069 to +0.0023",
      r.n_pairs == 6 and abs(r.pair_mean_diff + 0.0023) < 5e-5
      and abs(r.interval_lo + 0.0069) < 5e-5 and abs(r.interval_hi - 0.0023) < 5e-5)
check("Pair level: noise-aware and top-k circuits coincide at eight coordinates",
      all(abs(p.loc[(c, o, 0.5, "aware - full")].pair_mean_diff
              - p.loc[(c, o, 0.5, "topk - full")].pair_mean_diff) < 1e-12
          for c, o in (("dephase", "mild"), ("inhom_dephase", "strong"))))
q1 = p.loc[("dephase", "mild", 0.25, "aware - full")]
q2 = p.loc[("inhom_dephase", "strong", 0.25, "aware - full")]
check("Pair level, four coordinates: -0.050 and -0.042, intervals reaching "
      "above zero", abs(q1.pair_mean_diff + 0.050) < 5e-4
      and abs(q2.pair_mean_diff + 0.042) < 5e-4
      and abs(q1.interval_hi - 0.028) < 5e-4 and q2.interval_hi > 0)
g = pd.read_csv(RES / "phaseG_summary.csv")
gq = g[g.ratio == 0.25].pivot_table(index=["channel", "op"], columns="variant",
                                    values="pop_rel_noisy")
check("Aggressive gate removal degrades the risk on all five tasks",
      (gq["evict"] > 10 * gq["aware"]).all(),
      f"four-gate risk {gq['evict'].min():.2f} to {gq['evict'].max():.2f}")

# -------------------------------------------------- exhaustive controls (K)
k0 = pd.read_csv(RES / "phaseK0_checks.csv").iloc[0]
check("Exactly reduced circuit trains identically to the full circuit "
      "(risk 0.044915, coordinates agree to 1.2e-14)",
      k0.n_live == 10 and k0.n_free_gates == 6
      and abs(k0.risk_full - 0.044915) < 5e-7
      and abs(k0.risk_reduced - k0.risk_full) < 1e-12
      and k0.max_abs_phi_diff_live < 2e-14,
      f"{k0.max_abs_phi_diff_live:.1e}")
k1 = pd.read_csv(RES / "phaseK1_subsets.csv")
sel = k1[k1.is_cohcut == 1].iloc[0]
rank = int((k1.pop_rel_noisy < sel.pop_rel_noisy).sum()) + 1
check("All 45 eight-coordinate subsets: the selected subset has risk "
      "0.044937, within 0.05 % of the full circuit, and ranks fifth",
      len(k1) == 45 and abs(sel.pop_rel_noisy - 0.044937) < 5e-7
      and abs(sel.pop_rel_noisy / k0.risk_full - 1) < 5e-4 and rank == 5,
      f"rank {rank} of {len(k1)}")
check("Selected subset has the least function distortion (5.7e-4) and the "
      "most retained energy",
      abs(sel.fdist_wide - 5.7e-4) < 5e-6
      and sel.fdist_wide == k1.fdist_wide.min()
      and sel.retained_noiseless == k1.retained_noiseless.max())
s_fd = spearman(k1.retained_noiseless, k1.fdist_wide)
s_rk = spearman(k1.retained_noiseless, k1.pop_rel_noisy)
check("Retained energy correlates at -0.91 with function distortion and "
      "-0.21 with trained risk",
      abs(s_fd + 0.91) < 5e-3 and abs(s_rk + 0.21) < 6e-3,
      f"{s_fd:.3f}, {s_rk:.3f}")
k2 = pd.read_csv(RES / "phaseK2_gate_pairs.csv")
pp = k2[k2.is_pipeline_pair == 1].iloc[0]
check("All 45 live-gate pairs: removed pair has distortions 0.0044 (sample), "
      "4.1e-4 (population), 6.4e-5 (function)",
      len(k2) == 45 and abs(pp.sample_distortion - 0.0044) < 5e-5
      and abs(pp.pop_distortion - 4.1e-4) < 5e-6
      and abs(pp.fdist_wide - 6.4e-5) < 5e-7)
others = k2[k2.is_pipeline_pair == 0]
check("Removed pair is first on all three scores; next best function "
      "distortion 6.6e-3",
      all(pp[c] < others[c].min() for c in
          ("sample_distortion", "pop_distortion", "fdist_wide"))
      and abs(others.fdist_wide.min() - 6.6e-3) < 5e-5)
s_sp = spearman(k2.sample_distortion, k2.pop_distortion)
s_sf = spearman(k2.sample_distortion, k2.fdist_wide)
s_pf = spearman(k2.pop_distortion, k2.fdist_wide)
check("Gate-pair scores: sample and population correlate at 0.91, and at "
      "0.94 and 0.95 with function distortion",
      abs(s_sp - 0.91) < 5e-3 and abs(s_sf - 0.94) < 5e-3
      and abs(s_pf - 0.95) < 5e-3, f"{s_sp:.3f}, {s_sf:.3f}, {s_pf:.3f}")

# ------------------------------------------ prior-draw convergence (Appendix)
b2 = pd.read_csv(RES / "phaseB2_prior_convergence.csv")
fresh = b2[b2.analysis == "fresh_draws"]
check("Prior draws: retained fraction stable to 1e-6 on fresh sets of 20, "
      "50 and 100 draws, selection unchanged",
      len(fresh) == 3 and (fresh["topk"] - 0.99874673).abs().max() < 1e-6
      and fresh["note"].str.contains("dPi_eq=0").all())
check("Fisher identity holds at a fixed parameter point",
      "rel_err=0" in b2[b2.analysis == "fisher_identity"]["note"].iloc[0])

# ------------------------------------------------------------------ manifest
mf = json.load(open(RES / "paper_run_manifest.json"))
check("Paper-run manifest present with module, CSV and figure hashes",
      mf.get("mode") == "paper" and len(mf.get("module_sha256_16", {})) == 5
      and len(mf.get("output_csv_sha256_16", {})) >= 50
      and len(mf.get("figure_sha256_16", {})) == 5)
pkg = Path(__file__).parent / "cohcut"
ok = all(hashlib.sha256((d / f"{m}.py").read_bytes()).hexdigest()[:16] == h
         for m, h in mf["module_sha256_16"].items()
         for d in (pkg, RES / "cohcut_src"))
check("Module sources in cohcut/ and Results/cohcut_src/ match the manifest", ok)
ok = all(hashlib.sha256((RES / "figures" / f).read_bytes()).hexdigest()[:16] == h
         for f, h in mf["figure_sha256_16"].items())
check("Figures 1 to 5 match the manifest hashes", ok)
bad = [f for f, h in mf["output_csv_sha256_16"].items()
       if not (RES / f).exists()
       or hashlib.sha256((RES / f).read_bytes()).hexdigest()[:16] != h]
check("Every archived CSV matches its manifest hash", not bad,
      f"{len(mf['output_csv_sha256_16'])} files" if not bad else f"mismatch: {bad[:4]}")

print("=" * 72)
n_pass = sum(checks)
print(f"{n_pass}/{len(checks)} checks passed")
sys.exit(0 if n_pass == len(checks) else 1)
