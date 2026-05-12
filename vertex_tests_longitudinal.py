"""
Longitudinal vertex-wise analysis using three subject-level summaries:

  1. MEAN:  average displacement across all sessions per subject
           → best SNR for "what is this person's typical claustrum shape?"
  2. FIRST: displacement at the earliest session (youngest age)
           → pre-existing marker test (shape before psychosis onset?)
  3. SLOPE: within-subject rate of displacement change per year
           → is the claustrum deforming faster in psychosis subjects?
           (requires ≥2 sessions per subject)

Each summary is then tested with the same OLS model:
  summary_vertex ~ group + baseline_age + sex
  (where baseline_age = age at first visit for all three)

Uses permutation max-t FWER correction for the primary outcome
(schizo_or_psychose) and parametric FDR for sensitivity outcomes.
Fisher's exact test on zone overlap for mean vs first vs slope.

Outputs to ../shape_features/longitudinal/:
  vertex_stats_{strategy}_{contrast}_{hemi}.csv
  summary_comparison_{hemi}.txt
  mean_surface_{hemi}_{strategy}_zones.vtk

Usage:
  python vertex_tests_longitudinal.py [--n-perm 5000]
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats as sp_stats

REPO      = Path(__file__).resolve().parent.parent.parent
SHAPE_DIR = REPO / "shape_features"
OUT_DIR   = SHAPE_DIR / "longitudinal"
HEMIS     = ["lh", "rh"]

PRIMARY = "schizo_or_psychose"
SENSITIVITY = [
    "SCI_DI_Psychose_lifetime",
    "schizo_or_psychose_or_schizoaff",
]


def read_vtk_polydata(path):
    with open(path) as fh:
        lines = fh.readlines()
    i = 0
    while not lines[i].startswith("POINTS"):
        i += 1
    n_pts = int(lines[i].split()[1])
    i += 1
    pts = []
    while len(pts) < n_pts * 3:
        pts.extend(float(x) for x in lines[i].split())
        i += 1
    v = np.asarray(pts).reshape(n_pts, 3)
    while not lines[i].startswith("POLYGONS"):
        i += 1
    n_poly = int(lines[i].split()[1])
    i += 1
    faces = []
    for _ in range(n_poly):
        parts = lines[i].split()
        faces.append([int(parts[1]), int(parts[2]), int(parts[3])])
        i += 1
    return v, np.asarray(faces, dtype=np.int32)


def write_vtk_scalars(path, v, f, scalars):
    n_pts = v.shape[0]
    n_poly = f.shape[0]
    with open(path, "w") as fh:
        fh.write("# vtk DataFile Version 2.0\n")
        fh.write("claustrum longitudinal zones\n")
        fh.write("ASCII\n")
        fh.write("DATASET POLYDATA\n")
        fh.write(f"POINTS {n_pts} float\n")
        for p in v:
            fh.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
        fh.write(f"POLYGONS {n_poly} {n_poly * 4}\n")
        for t in f:
            fh.write(f"3 {t[0]} {t[1]} {t[2]}\n")
        fh.write(f"\nPOINT_DATA {n_pts}\n")
        for name, arr in scalars:
            assert len(arr) == n_pts
            fh.write(f"SCALARS {name} float 1\n")
            fh.write("LOOKUP_TABLE default\n")
            for x in arr:
                fh.write(f"{float(x):.6g}\n")


def multipletests_bh(p):
    n = len(p)
    order = np.argsort(p)
    p_sorted = p[order]
    fdr = np.minimum(1.0, np.minimum.accumulate(
        (p_sorted * n / np.arange(1, n + 1))[::-1])[::-1])
    result = np.empty(n)
    result[order] = fdr
    return result


def vectorized_ols_t(Y, group_vec, age_vec, sex_vec):
    n = Y.shape[0]
    X = np.column_stack([
        np.ones(n),
        group_vec.astype(np.float64),
        age_vec.astype(np.float64),
        sex_vec.astype(np.float64),
    ])
    XtX_inv = np.linalg.inv(X.T @ X)
    H = XtX_inv @ X.T
    beta = H @ Y
    resid = Y - X @ beta
    rss = (resid ** 2).sum(axis=0)
    df_resid = n - X.shape[1]
    sigma2 = rss / df_resid
    col_group = 1
    se = np.sqrt(sigma2 * XtX_inv[col_group, col_group])
    t = beta[col_group] / se
    return t, beta[col_group], df_resid


def permutation_max_t(Y, group_vec, age_vec, sex_vec, n_perm, rng):
    t_obs, beta_obs, df_resid = vectorized_ols_t(Y, group_vec, age_vec, sex_vec)
    p_param = 2 * sp_stats.t.sf(np.abs(t_obs), df=df_resid)
    p_fdr = multipletests_bh(p_param)

    max_t_null = np.empty(n_perm)
    for i in range(n_perm):
        perm_group = rng.permutation(group_vec)
        t_perm, _, _ = vectorized_ols_t(Y, perm_group, age_vec, sex_vec)
        max_t_null[i] = np.abs(t_perm).max()
        if (i + 1) % 1000 == 0:
            print(f"        perm {i+1}/{n_perm}", flush=True)

    p_perm = np.array([
        (max_t_null >= np.abs(t_obs[v])).sum() / n_perm
        for v in range(len(t_obs))
    ])
    return t_obs, beta_obs, p_param, p_fdr, p_perm, max_t_null


def compute_subject_summaries(disp, sessions, clinical, psych_subj):
    """Compute mean, first, and slope summaries per subject.

    Returns dict with keys 'mean', 'first', 'slope', each containing:
      Y: (n_subj, n_vert) array
      meta: DataFrame with sub, baseline_age, sex, + psychosis columns
    """
    merged = sessions.reset_index().merge(clinical, on=["sub", "ses"])
    merged = merged.merge(psych_subj, on="sub", how="left")
    n_vert = disp.shape[1]

    subjects = merged["sub"].unique()
    results = {
        "mean":  {"Y": [], "meta": []},
        "first": {"Y": [], "meta": []},
        "slope": {"Y": [], "meta": []},
    }

    for sub in subjects:
        mask = merged["sub"] == sub
        rows = merged[mask].sort_values("age")
        idxs = rows["index"].to_numpy()
        ages = rows["age"].to_numpy()
        baseline_age = ages[0]
        sex = rows["sex"].iloc[0]
        group = rows["group"].iloc[0]
        psych_vals = {c: rows[c].iloc[0] for c in psych_subj.columns if c != "sub"}

        sub_disp = disp[idxs]  # (n_sessions, n_vert)

        meta_row = {"sub": sub, "baseline_age": baseline_age,
                    "sex": sex, "group": group, **psych_vals}

        # Mean
        results["mean"]["Y"].append(sub_disp.mean(axis=0))
        results["mean"]["meta"].append(meta_row)

        # First visit
        results["first"]["Y"].append(sub_disp[0])
        results["first"]["meta"].append(meta_row)

        # Slope (requires ≥2 sessions)
        if len(ages) >= 2:
            age_centered = ages - ages.mean()
            denom = (age_centered ** 2).sum()
            if denom > 1e-10:
                slope = (age_centered[:, None] * sub_disp).sum(axis=0) / denom
                results["slope"]["Y"].append(slope)
                results["slope"]["meta"].append(meta_row)

    for key in results:
        results[key]["Y"] = np.stack(results[key]["Y"], axis=0).astype(np.float64)
        results[key]["meta"] = pd.DataFrame(results[key]["meta"])

    return results


def run_analysis(strategy, Y, meta, outcome_col, n_perm, rng, hemi, n_vert,
                 label, do_perm=True):
    """Run OLS + optional permutation for one strategy/outcome combination."""
    keep = meta[outcome_col].notna()
    Y_k = Y[keep.to_numpy()]
    meta_k = meta[keep].reset_index(drop=True)

    group = meta_k[outcome_col].astype(int).to_numpy()
    age = meta_k["baseline_age"].to_numpy()
    sex = pd.Categorical(meta_k["sex"]).codes.astype(float)

    n0 = int((group == 0).sum())
    n1 = int((group == 1).sum())

    if n0 < 5 or n1 < 5:
        print(f"      {strategy} {outcome_col}: {n0}/{n1} too small, skipping")
        return None, None

    if do_perm:
        t_obs, beta, p_param, p_fdr, p_perm, max_t_null = \
            permutation_max_t(Y_k, group, age, sex, n_perm, rng)
        n_fwer = int((p_perm < 0.05).sum())
    else:
        t_obs, beta, df_resid = vectorized_ols_t(Y_k, group, age, sex)
        p_param = 2 * sp_stats.t.sf(np.abs(t_obs), df=df_resid)
        p_fdr = multipletests_bh(p_param)
        p_perm = np.full(n_vert, np.nan)
        n_fwer = 0

    n_fdr = int((p_fdr < 0.05).sum())

    mask_0 = group == 0
    mask_1 = group == 1
    result = pd.DataFrame({
        "vertex": np.arange(1, n_vert + 1),
        "beta": beta,
        "t_stat": t_obs,
        "p_param": p_param,
        "p_fdr": p_fdr,
        "p_perm_fwer": p_perm,
        "mean_0": Y_k[mask_0].mean(axis=0),
        "mean_1": Y_k[mask_1].mean(axis=0),
    })

    tag = f"{strategy}_{outcome_col}"
    result.to_csv(OUT_DIR / f"vertex_stats_{tag}_{hemi}.csv", index=False)

    perm_str = f", FWER<0.05: {n_fwer}" if do_perm else ""
    print(f"      {strategy:6s} {outcome_col}: n={len(group)} ({n0}/{n1}), "
          f"FDR<0.05: {n_fdr}{perm_str}, max|t|={np.abs(t_obs).max():.3f}")

    sig = p_perm < 0.05 if do_perm else p_fdr < 0.05
    return sig, t_obs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    OUT_DIR.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(args.seed)

    clinical = pd.read_csv(REPO / "clinical_metadata.csv")
    psych_raw = pd.read_csv(REPO / "ef_histograms_with_psychose.csv")
    all_outcomes = [PRIMARY] + SENSITIVITY
    psych_subj = psych_raw.groupby("subject").first().reset_index()
    psych_subj = psych_subj[["subject"] + all_outcomes].rename(
        columns={"subject": "sub"})

    comparison_lines = []

    for hemi in HEMIS:
        print(f"\n{'='*60}")
        print(f"  {hemi.upper()}")
        print(f"{'='*60}")

        disp = np.load(SHAPE_DIR / f"disp_{hemi}.npy")
        sessions = pd.read_csv(SHAPE_DIR / f"sessions_{hemi}.csv")
        mesh_fp = SHAPE_DIR / f"mean_surface_{hemi}.vtk"
        v_mesh, faces = read_vtk_polydata(mesh_fp)
        n_vert = disp.shape[1]

        # Compute all three summaries
        summaries = compute_subject_summaries(
            disp, sessions, clinical, psych_subj)

        for strat in ["mean", "first", "slope"]:
            meta_s = summaries[strat]["meta"]
            n_total = len(meta_s)
            n_22q = (meta_s["group"] == "22q").sum()
            print(f"\n  Strategy: {strat.upper()} — {n_total} subjects "
                  f"({n_22q} 22q)")

        # ── HC vs 22q: permutation for all three strategies ──
        print(f"\n  --- HC vs 22q ---")
        hc22q_sigs = {}
        hc22q_ts = {}
        for strat in ["mean", "first", "slope"]:
            Y_s = summaries[strat]["Y"]
            meta_s = summaries[strat]["meta"].copy()
            meta_s["_hc22q"] = (meta_s["group"] == "22q").astype(float)
            group = meta_s["_hc22q"].to_numpy()
            age = meta_s["baseline_age"].to_numpy()
            sex = pd.Categorical(meta_s["sex"]).codes.astype(float)
            n0 = int((group == 0).sum())
            n1 = int((group == 1).sum())

            t_obs, beta, p_param, p_fdr, p_perm, _ = \
                permutation_max_t(Y_s, group, age, sex, args.n_perm, rng)
            n_fdr = int((p_fdr < 0.05).sum())
            n_fwer = int((p_perm < 0.05).sum())

            print(f"      {strat:6s}: n={len(group)} ({n0}/{n1}), "
                  f"FDR<0.05: {n_fdr}, FWER<0.05: {n_fwer}, "
                  f"max|t|={np.abs(t_obs).max():.3f}")

            hc22q_sigs[strat] = p_perm < 0.05
            hc22q_ts[strat] = t_obs

            pd.DataFrame({
                "vertex": np.arange(1, n_vert + 1),
                "beta": beta, "t_stat": t_obs,
                "p_param": p_param, "p_fdr": p_fdr,
                "p_perm_fwer": p_perm,
            }).to_csv(OUT_DIR / f"vertex_stats_{strat}_hc22q_{hemi}.csv",
                      index=False)

        # ── Within-22q psychosis: permutation for primary ──
        print(f"\n  --- Within-22q: {PRIMARY} ---")
        psych_sigs = {}
        psych_ts = {}
        for strat in ["mean", "first", "slope"]:
            Y_22q = summaries[strat]["Y"][
                summaries[strat]["meta"]["group"] == "22q"]
            meta_22q = summaries[strat]["meta"][
                summaries[strat]["meta"]["group"] == "22q"].copy()

            sig, t = run_analysis(
                strat, Y_22q, meta_22q, PRIMARY,
                args.n_perm, rng, hemi, n_vert,
                label=f"{strat}_{PRIMARY}", do_perm=True)
            psych_sigs[strat] = sig
            psych_ts[strat] = t

        # ── Sensitivity (parametric only) ──
        print(f"\n  --- Sensitivity analyses ---")
        for oc in SENSITIVITY:
            for strat in ["mean", "first", "slope"]:
                Y_22q = summaries[strat]["Y"][
                    summaries[strat]["meta"]["group"] == "22q"]
                meta_22q = summaries[strat]["meta"][
                    summaries[strat]["meta"]["group"] == "22q"].copy()
                run_analysis(
                    strat, Y_22q, meta_22q, oc,
                    args.n_perm, rng, hemi, n_vert,
                    label=f"{strat}_{oc}", do_perm=False)

        # ── Comparison table ──
        comp = [f"\n{hemi.upper()} — Strategy comparison (primary: {PRIMARY})",
                f"{'Strategy':>8s} | {'HC-vs-22q FWER':>16s} | {'Psychosis FWER':>16s} | {'Psychosis FDR':>14s}",
                "-" * 65]
        for strat in ["mean", "first", "slope"]:
            n_hc = int(hc22q_sigs[strat].sum()) if hc22q_sigs[strat] is not None else 0
            n_ps_fwer = int(psych_sigs[strat].sum()) if psych_sigs[strat] is not None else 0
            # Read back FDR from file
            fp = OUT_DIR / f"vertex_stats_{strat}_{PRIMARY}_{hemi}.csv"
            if fp.exists():
                d = pd.read_csv(fp)
                n_ps_fdr = int((d["p_fdr"] < 0.05).sum())
            else:
                n_ps_fdr = 0
            comp.append(f"{strat:>8s} | {n_hc:>16d} | {n_ps_fwer:>16d} | {n_ps_fdr:>14d}")

        comp_str = "\n".join(comp)
        print(comp_str)
        comparison_lines.append(comp_str)

        # ── Zone VTK for the MEAN strategy (best SNR) ──
        if psych_sigs["mean"] is not None and hc22q_sigs["mean"] is not None:
            sig_hc = hc22q_sigs["mean"]
            sig_ps = psych_sigs["mean"]
            zone = np.zeros(n_vert, dtype=np.float32)
            zone[sig_hc & ~sig_ps] = 1.0
            zone[~sig_hc & sig_ps] = 2.0
            zone[sig_hc & sig_ps]  = 3.0

            scalars = [
                ("zone", zone),
                ("disp_22q_t", hc22q_ts["mean"].astype(np.float32)),
                ("disp_psychosis_t", psych_ts["mean"].astype(np.float32)),
            ]
            write_vtk_scalars(
                OUT_DIR / f"mean_surface_{hemi}_mean_zones.vtk",
                v_mesh, faces, scalars)
            print(f"\n  Zones (mean strategy, FWER):")
            for z, lab in [(0,"neither"),(1,"22q only"),(2,"psychosis only"),(3,"conjunction")]:
                n = int((zone==z).sum())
                print(f"    Zone {z} ({lab}): {n} ({100*n/n_vert:.1f}%)")

    # Save comparison
    with open(OUT_DIR / "strategy_comparison.txt", "w") as f:
        f.write("\n\n".join(comparison_lines))

    print(f"\n{'='*60}")
    print(f"Done. Results in {OUT_DIR}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
