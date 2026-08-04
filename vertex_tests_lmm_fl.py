"""
vertex_tests_lmm_fl.py

Per-vertex random-intercept LMM with Freedman-Lane (FL) partial permutation
and cluster-mass FWER correction. Three contrasts tested independently:

    C1  group      main effect of diagnosis at age 15 (b1)
    C2  age        main effect of age across both groups (b2)
    C3  groupXage  group x age interaction (b3)  -- primary

Estimation: pooled OLS for the fixed effects (BLUE for a random-intercept
LMM, Winkler et al. 2014 sec 5) with Liang-Zeger cluster-robust SE
clustered by subject.

Inference: cluster-mass permutation on the mesh.
  - cluster-forming threshold |t| > 2.0 (default)
  - cluster statistic = sum of |t| within each connected component
  - adjacency from mesh faces (edge-connected)
  - null distribution from Freedman-Lane partial permutation:
       1. fit reduced model omitting the tested column
       2. sign-flip the reduced residuals at SUBJECT level (Wild-FL,
          Winkler et al. 2014 sec 3)
       3. reconstruct y_perm = fitted_red + sign_flipped_residuals
       4. refit full model on y_perm; extract cluster-robust t for the
          tested coef
       5. record max cluster mass under the null
  - p_cluster = fraction of perms with max_null_mass >= observed_mass

Subject-level sign-flipping is the standard exchangeability scheme for
irregular longitudinal data (different visit counts per subject) and
preserves within-subject correlation structure under the null.

References:
  Freedman, D., Lane, D. (1983) A nonstochastic interpretation of reported
    significance levels. J Bus Econ Stat 1:292-298.
  Anderson, M.J., Robinson, J. (2001) Permutation tests for linear models.
    Aust NZ J Stat 43:75-88.
  Liang, K.Y., Zeger, S.L. (1986) Longitudinal data analysis using
    generalized linear models. Biometrika 73:13-22.
  Winkler, A.M., Ridgway, G.R., Webster, M.A., Smith, S.M., Nichols, T.E.
    (2014) Permutation inference for the general linear model.
    NeuroImage 92:381-397.
  Nichols, T.E., Holmes, A.P. (2002) Nonparametric permutation tests for
    functional neuroimaging. Hum Brain Mapp 15:1-25.

Outputs to ../../shape_features/lmm_fl/:
  vertex_stats_{contrast}_{hemi}.csv     vertex, beta, t, cluster_id, cluster_p, sig_cluster
  cluster_summary_{contrast}_{hemi}.csv  cluster_id, n_vertices, mass, p_cluster
  null_max_cluster_mass_{contrast}_{hemi}.npy
  mean_surface_{hemi}_{contrast}.vtk     painted with t_stat, cluster_id, sig_cluster

Usage:
  python vertex_tests_lmm_fl.py [--n-perm 5000] [--cft 2.0] [--age-center 15]
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import sparse
from scipy.sparse.csgraph import connected_components

REPO      = Path(__file__).resolve().parent.parent.parent
SHAPE_DIR = REPO / "shape_features"
OUT_DIR   = SHAPE_DIR / "lmm_fl"
HEMIS     = ["lh", "rh"]

# Columns in the FULL design X_full = [intercept, group, age_c, group*age_c, sex]
COL_NAMES = ["intercept", "group", "age_c", "groupXage", "sex"]
CONTRASTS = {
    "group":     1,
    "age":       2,
    "groupXage": 3,
}


# -----------------------------------------------------------------------------
# I/O
# -----------------------------------------------------------------------------
def read_vtk_polydata(path):
    with open(path) as fh:
        lines = fh.readlines()
    i = 0
    while not lines[i].startswith("POINTS"):
        i += 1
    n_pts = int(lines[i].split()[1]); i += 1
    pts = []
    while len(pts) < n_pts * 3:
        pts.extend(float(x) for x in lines[i].split()); i += 1
    v = np.asarray(pts).reshape(n_pts, 3)
    while not lines[i].startswith("POLYGONS"):
        i += 1
    n_poly = int(lines[i].split()[1]); i += 1
    faces = []
    for _ in range(n_poly):
        parts = lines[i].split()
        faces.append([int(parts[1]), int(parts[2]), int(parts[3])]); i += 1
    return v, np.asarray(faces, dtype=np.int32)


def write_vtk_scalars(path, v, f, scalars):
    n_pts, n_poly = v.shape[0], f.shape[0]
    with open(path, "w") as fh:
        fh.write("# vtk DataFile Version 2.0\nclaustrum lmm-fl\nASCII\n")
        fh.write("DATASET POLYDATA\n")
        fh.write(f"POINTS {n_pts} float\n")
        for p in v:
            fh.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
        fh.write(f"POLYGONS {n_poly} {n_poly*4}\n")
        for t in f:
            fh.write(f"3 {t[0]} {t[1]} {t[2]}\n")
        fh.write(f"\nPOINT_DATA {n_pts}\n")
        for name, arr in scalars:
            fh.write(f"SCALARS {name} float 1\nLOOKUP_TABLE default\n")
            for x in arr:
                fh.write(f"{float(x):.6g}\n")


# -----------------------------------------------------------------------------
# Mesh adjacency and cluster machinery
# -----------------------------------------------------------------------------
def mesh_adjacency(faces, n_vert):
    rows, cols = [], []
    for tri in faces:
        for a, b in [(0, 1), (1, 2), (2, 0)]:
            rows += [tri[a], tri[b]]
            cols += [tri[b], tri[a]]
    adj = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.int8), (rows, cols)),
        shape=(n_vert, n_vert),
    )
    adj.sum_duplicates()
    return adj


def cluster_masses(t_abs, mask, adj):
    """Connected components of `mask` over `adj`. Returns:
       labels (n_vert,) int -- 0 = below threshold, 1..K cluster IDs
       masses (K,)            -- sum of |t| within each cluster
       sizes  (K,)            -- vertex count per cluster
    """
    n_vert = adj.shape[0]
    if not mask.any():
        return np.zeros(n_vert, dtype=np.int32), np.array([]), np.array([])
    sub = adj[mask][:, mask]
    n_comp, sub_labels = connected_components(sub, directed=False)
    labels = np.zeros(n_vert, dtype=np.int32)
    labels[mask] = sub_labels + 1
    masses = np.zeros(n_comp)
    sizes = np.zeros(n_comp, dtype=np.int32)
    for k in range(n_comp):
        verts = (sub_labels == k)
        idx = np.where(mask)[0][verts]
        masses[k] = t_abs[idx].sum()
        sizes[k] = verts.sum()
    return labels, masses, sizes


# -----------------------------------------------------------------------------
# Cluster-robust SE via the projected-score trick
#
#   t = beta_p / sqrt(Var_p)
#   Var_p = a' M a   where a = (X'X)^-1 e_p,   M = sum_c (X_c' e_c)(X_c' e_c)'
#         = sum_c (a' X_c' e_c)^2
#         = sum_c (w_c' e_c)^2     with w = X a
#
# So if we precompute w (length N), the per-vertex SE^2 is just:
#   q[c, v] = sum_{i in c} w[i] * e[i, v]
#   SE^2[v] = sum_c q[c, v]^2
# That's a single sparse aggregation per permutation -- no per-vertex
# matrix algebra. This is the key efficiency trick.
# -----------------------------------------------------------------------------
def make_cluster_summer(sub_idx, n_sub):
    """Build sparse (n_sub, n_ses) summation matrix S so that S @ z aggregates
       session-level values z into per-subject sums."""
    n_ses = len(sub_idx)
    return sparse.csr_matrix(
        (np.ones(n_ses), (sub_idx, np.arange(n_ses))),
        shape=(n_sub, n_ses),
    )


def cluster_robust_t(Y, X, col_idx, H, w, S):
    """Vectorised cluster-robust t for X[:, col_idx] across all vertices of Y.

    Y       : (N, V)
    X       : (N, P)
    col_idx : index of the coef being tested
    H       : (P, N)  -- precomputed (X'X)^-1 X'
    w       : (N,)    -- precomputed X @ (X'X)^-1[:, col_idx]
    S       : sparse (n_sub, N) cluster summation matrix

    Returns t (V,), beta (V,)
    """
    beta = H @ Y                                # (P, V)
    resid = Y - X @ beta                        # (N, V)
    z = w[:, None] * resid                      # (N, V)
    q = S @ z                                   # (n_sub, V) -- per-cluster score
    se_sq = (q * q).sum(axis=0)                 # (V,)
    t = beta[col_idx] / np.sqrt(se_sq + 1e-30)
    return t, beta[col_idx]


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm",     type=int,   default=5000)
    ap.add_argument("--cft",        type=float, default=2.0,
                    help="cluster-forming threshold on |t|")
    ap.add_argument("--age-center", type=float, default=15.0)
    ap.add_argument("--age-min", type=float, default=5.0,
                    help="lower bound of the developmental age window (inclusive)")
    ap.add_argument("--age-max", type=float, default=35.0,
                    help="upper bound of the developmental age window (inclusive)")
    ap.add_argument("--seed",       type=int,   default=42)
    ap.add_argument("--metadata",   default=str(REPO / "clinical_metadata_full.csv"))
    ap.add_argument("--feature",    default="disp",
                    help="vertex feature npy prefix: 'disp' (default) or 'thickness'. "
                         "Reads {feature}_{hemi}.npy; non-disp writes to lmm_fl_{feature}/")
    ap.add_argument("--scanner-by-age", action="store_true",
                    help="Add scanner * age_c interaction terms as nuisance "
                         "covariates (one per non-reference scanner dummy). "
                         "Output dir gets _scnXage suffix.")
    ap.add_argument("--etiv", action="store_true",
                    help="Add log(eTIV) as a nuisance covariate to control "
                         "for global brain volume. Sessions missing eTIV are "
                         "dropped. eTIV source: measure_eTIV in "
                         "all_fs_volumes_cognitive.csv. Output dir gets "
                         "_eTIV suffix.")
    ap.add_argument("--claustrum-vol", action="store_true",
                    help="Add log(hemi-specific claustrum volume) as a "
                         "nuisance covariate to control for local structure "
                         "size (distinct from global TIV). For each hemi, "
                         "the volume column from synthseg_volumes_full.csv "
                         "matching that hemi is used. Output dir gets "
                         "_clauvol suffix.")
    ap.add_argument("--tiv-synthseg", action="store_true",
                    help="Add log(TIV_synthseg) as a nuisance covariate "
                         "using the SynthSeg whole-brain TIV (99.9%% "
                         "coverage of the canonical cohort) instead of the "
                         "partial-coverage FreeSurfer eTIV. Source: "
                         "synthseg_wholebrain_volumes.csv. Output dir gets "
                         "_TIVsyn suffix.")
    ap.add_argument("--exclude-scanner", action="append",
                    default=[
                        "7T_Siemens_MAGNETOM_Terra.X",
                        "7T_Siemens_MAGNETOM_Terra.X_Biotech",
                        "1.5T_Philips_Achieva",
                        "1.5T_Philips_Achieva_HUG",
                        "1.5T_Philips_Intera_Achieva",
                        "1.5T_Philips_Gyroscan_Intera_HUG",
                        "1.5T_Siemens_Avanto",
                        "1.5T_other_MARCONI_MEDICAL_SYSTEMS,_INC._Eclipse_1.5T",
                        # Lone unresolved HUG session (sub-5850 ses-2):
                        # excluded so the LMM scanner factor stays at
                        # exactly 3 levels (Trio / Prisma / Prisma_fit).
                        "3T_Siemens_HUG",
                    ],
                    help="Scanner tag(s) to exclude (can be repeated). "
                         "Defaults drop all DICOM-verified non-3T-Siemens "
                         "sessions and the lone unresolved HUG session. "
                         "BBL TrioTim sessions are retained as 'Trio' "
                         "(same Siemens 3 T model as HUG TrioTim).")
    args = ap.parse_args()

    # Per-run output directory; sensitivity runs go to a suffix-tagged dir.
    out_dir = OUT_DIR
    suffix = ""
    if args.feature != "disp":
        suffix += f"_{args.feature}"
    if args.scanner_by_age:
        suffix += "_scnXage"
    if args.etiv:
        suffix += "_eTIV"
    if args.claustrum_vol:
        suffix += "_clauvol"
    if args.tiv_synthseg:
        suffix += "_TIVsyn"
    if suffix:
        out_dir = SHAPE_DIR / (OUT_DIR.name + suffix)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    clinical = pd.read_csv(args.metadata)

    if args.etiv:
        cog_fp = Path("/Users/aaronalthauser/MRI_local/myMixedModelsTrajectories/"
                      "all_fs_volumes_cognitive.csv")
        etiv = pd.read_csv(cog_fp,
                           usecols=["subject", "session", "measure_eTIV"],
                           low_memory=False).rename(
            columns={"subject": "sub", "session": "ses",
                     "measure_eTIV": "eTIV"})
        etiv = etiv.dropna(subset=["eTIV"])
        clinical = clinical.merge(etiv, on=["sub", "ses"], how="left")
        print(f"  eTIV merged: {clinical['eTIV'].notna().sum()} sessions "
              f"with eTIV / {len(clinical)} clinical rows")

    if args.claustrum_vol:
        vol_fp = SHAPE_DIR / "synthseg_volumes_full.csv"
        vols = pd.read_csv(vol_fp)[["sub", "ses",
                                    "lh_claustrum_vol_mm3",
                                    "rh_claustrum_vol_mm3"]]
        clinical = clinical.merge(vols, on=["sub", "ses"], how="left")
        print(f"  claustrum_vol merged: LH non-null = "
              f"{clinical['lh_claustrum_vol_mm3'].notna().sum()}, "
              f"RH non-null = {clinical['rh_claustrum_vol_mm3'].notna().sum()} "
              f"/ {len(clinical)} clinical rows")

    if args.tiv_synthseg:
        wb_fp = SHAPE_DIR / "synthseg_wholebrain_volumes.csv"
        wb = pd.read_csv(wb_fp)[["sub", "ses", "TIV_synthseg"]].rename(
            columns={"TIV_synthseg": "TIVsyn"})
        wb = wb.dropna(subset=["TIVsyn"])
        clinical = clinical.merge(wb, on=["sub", "ses"], how="left")
        print(f"  TIV_synthseg merged: {clinical['TIVsyn'].notna().sum()} "
              f"sessions with TIV / {len(clinical)} clinical rows")

    for hemi in HEMIS:
        print(f"\n{'='*60}\n  {hemi.upper()}\n{'='*60}")

        disp = np.load(SHAPE_DIR / f"{args.feature}_{hemi}.npy").astype(np.float64)
        sessions = pd.read_csv(SHAPE_DIR / f"sessions_{hemi}.csv")
        sessions["row"] = np.arange(len(sessions))
        v_mesh, faces = read_vtk_polydata(SHAPE_DIR / f"mean_surface_{hemi}.vtk")
        n_vert = disp.shape[1]
        adj = mesh_adjacency(faces, n_vert)

        merged = sessions.merge(clinical, on=["sub", "ses"], how="left")
        needed = ["group", "age", "sex", "scanner"]
        if args.etiv:
            needed.append("eTIV")
        if args.claustrum_vol:
            needed.append(f"{hemi}_claustrum_vol_mm3")
        if args.tiv_synthseg:
            needed.append("TIVsyn")
        keep = merged[needed].notna().all(axis=1)
        if (~keep).any():
            print(f"  dropping {(~keep).sum()} sessions with missing covariates"
                  f" ({'/'.join(needed)})")
        merged = merged[keep].reset_index(drop=True)

        in_range = (merged["age"] >= args.age_min) & (merged["age"] <= args.age_max)
        if (~in_range).any():
            print(f"  dropping {(~in_range).sum()} sessions outside age "
                  f"[{args.age_min}, {args.age_max}]")
        merged = merged[in_range].reset_index(drop=True)

        if args.exclude_scanner:
            drop_mask = merged["scanner"].isin(args.exclude_scanner)
            if drop_mask.any():
                print(f"  excluding {drop_mask.sum()} sessions on scanners: "
                      f"{sorted(set(args.exclude_scanner))}")
                merged = merged[~drop_mask].reset_index(drop=True)

        Y = disp[merged["row"].to_numpy()]            # (N, V)

        group_vec = (merged["group"] == "22q").astype(float).to_numpy()
        age_c = merged["age"].to_numpy() - args.age_center
        sex = pd.Categorical(merged["sex"]).codes.astype(float)
        # Scanner dummies (reference = HUG, the largest scanner group)
        scanner_levels = sorted(merged["scanner"].unique())
        ref_scanner = "3T_Siemens_HUG" if "3T_Siemens_HUG" in scanner_levels else scanner_levels[0]
        scanner_dummies = []
        scanner_dummy_names = []
        for lvl in scanner_levels:
            if lvl == ref_scanner:
                continue
            scanner_dummies.append((merged["scanner"] == lvl).astype(float).to_numpy())
            scanner_dummy_names.append(f"scanner_{lvl}")
        print(f"  scanner reference: {ref_scanner}; dummies: {scanner_dummy_names}")
        sub_arr = merged["sub"].to_numpy()
        sub_ids, sub_idx = np.unique(sub_arr, return_inverse=True)
        n_sub, n_ses = len(sub_ids), len(merged)
        n_22q = int(pd.unique(merged.loc[group_vec == 1, "sub"]).shape[0])
        print(f"  sessions: {n_ses}  subjects: {n_sub}  ({n_22q} 22q)  "
              f"vertices: {n_vert}")

        # Full design: [1, group, age_c, group*age_c, sex, scanner_dummies,
        # (optional) scanner * age_c interactions]
        scanner_x_age = []
        if args.scanner_by_age:
            scanner_x_age = [sd * age_c for sd in scanner_dummies]
            print(f"  scanner×age interaction: INCLUDED "
                  f"({len(scanner_x_age)} dummies)")
        etiv_cols = []
        if args.etiv:
            log_etiv = np.log(merged["eTIV"].to_numpy())
            log_etiv_c = log_etiv - log_etiv.mean()  # center for numeric stability
            etiv_cols = [log_etiv_c]
            print(f"  log(eTIV) covariate: INCLUDED  "
                  f"(mean log eTIV={log_etiv.mean():.3f})")
        clauvol_cols = []
        if args.claustrum_vol:
            vol_arr = merged[f"{hemi}_claustrum_vol_mm3"].to_numpy()
            log_vol = np.log(vol_arr)
            log_vol_c = log_vol - log_vol.mean()
            clauvol_cols = [log_vol_c]
            print(f"  log({hemi}_claustrum_vol) covariate: INCLUDED  "
                  f"(mean log vol={log_vol.mean():.3f})")
        tivsyn_cols = []
        if args.tiv_synthseg:
            log_tivsyn = np.log(merged["TIVsyn"].to_numpy())
            log_tivsyn_c = log_tivsyn - log_tivsyn.mean()
            tivsyn_cols = [log_tivsyn_c]
            print(f"  log(TIV_synthseg) covariate: INCLUDED  "
                  f"(mean log TIV={log_tivsyn.mean():.3f})")
        X_full = np.column_stack([
            np.ones(n_ses),
            group_vec,
            age_c,
            group_vec * age_c,
            sex,
            *scanner_dummies,
            *scanner_x_age,
            *etiv_cols,
            *clauvol_cols,
            *tivsyn_cols,
        ])
        S = make_cluster_summer(sub_idx, n_sub)
        XtX_inv_full = np.linalg.inv(X_full.T @ X_full)
        H_full = XtX_inv_full @ X_full.T

        for cname, col_idx in CONTRASTS.items():
            print(f"\n  --- contrast: {cname}  (testing {COL_NAMES[col_idx]}) ---")

            # Reduced design = drop the column being tested
            keep_cols = [c for c in range(X_full.shape[1]) if c != col_idx]
            X_red = X_full[:, keep_cols]
            H_red = np.linalg.inv(X_red.T @ X_red) @ X_red.T
            beta_red = H_red @ Y                          # (P-1, V)
            fitted_red = X_red @ beta_red                 # (N, V)
            e_red = Y - fitted_red                        # (N, V)

            # Precompute SE machinery for the FULL model at this contrast
            a = XtX_inv_full[:, col_idx]                  # (P,)
            w = X_full @ a                                # (N,)

            # Observed
            t_obs, beta_obs = cluster_robust_t(Y, X_full, col_idx, H_full, w, S)
            mask_obs = np.abs(t_obs) > args.cft
            labels_obs, masses_obs, sizes_obs = cluster_masses(
                np.abs(t_obs), mask_obs, adj)
            max_obs = masses_obs.max() if masses_obs.size else 0.0
            print(f"    observed: {len(masses_obs)} clusters above |t|>{args.cft}, "
                  f"max mass={max_obs:.1f}, max |t|={np.abs(t_obs).max():.3f}")

            # FL permutation
            null_max_mass = np.zeros(args.n_perm)
            for p in range(args.n_perm):
                s_sub = rng.choice([-1.0, 1.0], size=n_sub)
                s_ses = s_sub[sub_idx]
                Y_perm = fitted_red + s_ses[:, None] * e_red
                t_perm, _ = cluster_robust_t(
                    Y_perm, X_full, col_idx, H_full, w, S)
                mask_p = np.abs(t_perm) > args.cft
                _, masses_p, _ = cluster_masses(np.abs(t_perm), mask_p, adj)
                null_max_mass[p] = masses_p.max() if masses_p.size else 0.0
                if (p + 1) % 500 == 0:
                    print(f"      perm {p+1}/{args.n_perm}", flush=True)

            # Cluster p-values
            cluster_p = np.array([
                (null_max_mass >= m).sum() / args.n_perm for m in masses_obs])
            n_sig = int((cluster_p < 0.05).sum())
            print(f"    significant clusters (p<0.05): {n_sig}")
            for k, (sz, mss, pv) in enumerate(zip(sizes_obs, masses_obs, cluster_p), 1):
                star = " *" if pv < 0.05 else ""
                if pv < 0.05 or sz > 50:
                    print(f"      cluster {k}: n={sz}, mass={mss:.1f}, p={pv:.4f}{star}")

            # Persist outputs
            sig_mask = np.zeros(n_vert, dtype=bool)
            for k, pv in enumerate(cluster_p, 1):
                if pv < 0.05:
                    sig_mask |= (labels_obs == k)
            cp_per_vert = np.full(n_vert, np.nan)
            for k, pv in enumerate(cluster_p, 1):
                cp_per_vert[labels_obs == k] = pv

            pd.DataFrame({
                "vertex":      np.arange(1, n_vert + 1),
                "beta":        beta_obs,
                "t_stat":      t_obs,
                "cluster_id":  labels_obs,
                "cluster_p":   cp_per_vert,
                "sig_cluster": sig_mask.astype(int),
            }).to_csv(out_dir / f"vertex_stats_{cname}_{hemi}.csv", index=False)

            if masses_obs.size:
                pd.DataFrame({
                    "cluster_id": np.arange(1, len(masses_obs) + 1),
                    "n_vertices": sizes_obs,
                    "mass":       masses_obs,
                    "p_cluster":  cluster_p,
                }).to_csv(out_dir / f"cluster_summary_{cname}_{hemi}.csv",
                          index=False)

            write_vtk_scalars(
                out_dir / f"mean_surface_{hemi}_{cname}.vtk",
                v_mesh, faces,
                [("t_stat", t_obs),
                 ("cluster_id", labels_obs.astype(np.float32)),
                 ("sig_cluster", sig_mask.astype(np.float32))],
            )
            np.save(out_dir / f"null_max_cluster_mass_{cname}_{hemi}.npy",
                    null_max_mass)

    print(f"\nDone. Results in {out_dir}/")


if __name__ == "__main__":
    main()
