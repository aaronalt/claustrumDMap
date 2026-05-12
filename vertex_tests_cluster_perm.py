"""
Cluster-based permutation testing for vertex-wise analyses.

For each contrast, at each permutation:
  1. Compute vertex-wise t-statistics
  2. Threshold at a cluster-forming threshold (CFT)
  3. Find connected clusters on the mesh
  4. Record the size of the largest cluster

The observed clusters are significant if their size exceeds the 95th
percentile of the permutation null distribution of max cluster sizes.

Runs at two CFTs (p<0.01 and p<0.001) for robustness.

Contrasts:
  - HC vs 22q (first visit, + eTIV)
  - Within-22q psychosis (first visit, + eTIV, primary: schizo_or_psychose)

Outputs to ../shape_features/cluster_perm/:
  cluster_results_{contrast}_{hemi}.txt     — cluster table
  vertex_stats_{contrast}_{hemi}.csv        — per-vertex stats with cluster IDs
  mean_surface_{hemi}_clusters.vtk          — colored VTK with cluster labels
  mean_surface_{hemi}_zones_cluster.vtk     — zone decomposition using cluster masks

Usage:
  python vertex_tests_cluster_perm.py [--n-perm 5000]
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats as sp_stats

REPO      = Path(__file__).resolve().parent.parent.parent
SHAPE_DIR = REPO / "shape_features"
OUT_DIR   = SHAPE_DIR / "cluster_perm"
HEMIS     = ["lh", "rh"]

FS_VOL_FP = Path("/Users/aaronalthauser/MRI_local/myMixedModelsTrajectories/all_fs_volumes.csv")
PRIMARY = "SCI_DI_Schizoaffective_lifetime"
"""
              Variable                │ n=1 │ n=0 │ Prevalence │                                                                      
  ├───────────────────────────────────────┼─────┼─────┼────────────┤                                                                   
  │ SIPS_group_stable_1_prog_0            │ 99  │ 76  │ 56.6%      │
  ├───────────────────────────────────────┼─────┼─────┼────────────┤
  │ PPS_pos_neg                           │ 105 │ 70  │ 60.0%      │                                                                      
  ├───────────────────────────────────────┼─────┼─────┼────────────┤                                                                      
  │ SCI_DI_symtomes_psychotiques_lifetime │ 76  │ 99  │ 43.4%      │                                                                      
  ├───────────────────────────────────────┼─────┼─────┼────────────┤                                                                      
  │ SCI_DI_Hallucination_lifetime         │ 64  │ 111 │ 36.6%      │                                                                      
  ├───────────────────────────────────────┼─────┼─────┼────────────┤                                                                      
  │ SCI_DI_Delire_lifetime                │ 35  │ 140 │ 20.0%      │                                                                      
  ├───────────────────────────────────────┼─────┼─────┼────────────┤                                                                      
  │ schizo_or_psychose                    │ 21  │ 154 │ 12.0%      │                                                                      
  ├───────────────────────────────────────┼─────┼─────┼────────────┤                                                                      
  │ schizo_or_psychose_or_schizoaff       │ 24  │ 151 │ 13.7%      │                                                                      
  ├───────────────────────────────────────┼─────┼─────┼────────────┤                                                                      
  │ SCI_DI_Schizophrenie_lifetime         │ 13  │ 162 │ 7.4%       │                                                                      
  ├───────────────────────────────────────┼─────┼─────┼────────────┤                                                                      
  │ SCI_DI_Psychose_lifetime              │ 18  │ 157 │ 10.3%      │                                                                      
  ├───────────────────────────────────────┼─────┼─────┼────────────┤                                                                      
  │ SCI_DI_Schizoaffective_lifetime       │ 8   │ 167 │ 4.6%    
"""
# Two cluster-forming thresholds
CFTS = {
    "cft01":  0.01,
    "cft001": 0.001,
}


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
        fh.write("claustrum cluster permutation\n")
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


def build_adjacency(faces, n_vert):
    adj = [set() for _ in range(n_vert)]
    for f in faces:
        adj[f[0]].update([f[1], f[2]])
        adj[f[1]].update([f[0], f[2]])
        adj[f[2]].update([f[0], f[1]])
    return adj


def find_clusters(sig_mask, adj):
    """Find connected components among significant vertices.
    Returns list of arrays of vertex indices, sorted largest first."""
    visited = np.zeros(len(sig_mask), dtype=bool)
    clusters = []
    for seed in np.where(sig_mask)[0]:
        if visited[seed]:
            continue
        cluster = []
        stack = [seed]
        while stack:
            v = stack.pop()
            if visited[v]:
                continue
            visited[v] = True
            if sig_mask[v]:
                cluster.append(v)
                stack.extend(adj[v])
        if cluster:
            clusters.append(np.array(cluster))
    clusters.sort(key=len, reverse=True)
    return clusters


def max_cluster_size(t_map, t_thresh, adj):
    """Threshold t-map and return size of largest cluster.
    Positive and negative clusters are found SEPARATELY to prevent
    merging of opposite-sign effects through mesh adjacency."""
    best = 0
    for sign_mask in [t_map > t_thresh, t_map < -t_thresh]:
        if not sign_mask.any():
            continue
        clusters = find_clusters(sign_mask, adj)
        if clusters:
            best = max(best, len(clusters[0]))
    return best


def vectorized_ols_t(Y, group_vec, age_vec, sex_vec, etiv_vec, extra_covs=None):
    n = Y.shape[0]
    cols = [np.ones(n), group_vec.astype(np.float64),
            age_vec.astype(np.float64), sex_vec.astype(np.float64),
            etiv_vec.astype(np.float64)]
    if extra_covs is not None:
        cols.append(extra_covs.astype(np.float64))
    X = np.column_stack(cols)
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


def cluster_permutation_test(Y, group_vec, age_vec, sex_vec, etiv_vec,
                             adj, n_perm, rng, cft_p_values, extra_covs=None):
    """Run cluster-based permutation for multiple CFTs simultaneously."""
    t_obs, beta_obs, df_resid = vectorized_ols_t(
        Y, group_vec, age_vec, sex_vec, etiv_vec, extra_covs)

    # t thresholds for each CFT (two-sided, so use 1 - cft/2)
    t_thresholds = {
        name: sp_stats.t.ppf(1 - p / 2, df=df_resid)
        for name, p in cft_p_values.items()
    }

    # Observed clusters at each CFT — positive and negative SEPARATELY
    obs_clusters = {}
    obs_max_size = {}
    for name, t_thresh in t_thresholds.items():
        pos_clusters = find_clusters(t_obs > t_thresh, adj)
        neg_clusters = find_clusters(t_obs < -t_thresh, adj)
        # Tag each cluster with its sign for reporting
        all_clusters = []
        for cl in pos_clusters:
            all_clusters.append(("pos", cl))
        for cl in neg_clusters:
            all_clusters.append(("neg", cl))
        all_clusters.sort(key=lambda x: len(x[1]), reverse=True)
        obs_clusters[name] = all_clusters
        obs_max_size[name] = len(all_clusters[0][1]) if all_clusters else 0

    # Permutation null: max cluster size per CFT per permutation
    null_max = {name: np.zeros(n_perm) for name in t_thresholds}
    for i in range(n_perm):
        perm_group = rng.permutation(group_vec)
        t_perm, _, _ = vectorized_ols_t(
            Y, perm_group, age_vec, sex_vec, etiv_vec, extra_covs)
        for name, t_thresh in t_thresholds.items():
            null_max[name][i] = max_cluster_size(t_perm, t_thresh, adj)
        if (i + 1) % 500 == 0:
            print(f"        perm {i+1}/{n_perm}", flush=True)

    # Cluster-level p-values
    cluster_results = {}
    for name in t_thresholds:
        crit_95 = np.percentile(null_max[name], 95)
        results = []
        for j, (sign, cl) in enumerate(obs_clusters[name]):
            cl_size = len(cl)
            cl_p = (null_max[name] >= cl_size).sum() / n_perm
            cl_mean_t = t_obs[cl].mean()
            cl_peak_t = t_obs[cl][np.argmax(np.abs(t_obs[cl]))]
            results.append({
                "cluster_id": j + 1,
                "size": cl_size,
                "p_cluster": cl_p,
                "significant": cl_p < 0.05,
                "mean_t": cl_mean_t,
                "peak_t": cl_peak_t,
                "direction": sign,
            })
        cluster_results[name] = {
            "clusters": results,
            "null_95th": crit_95,
            "t_threshold": t_thresholds[name],
        }

    # Parametric vertex-wise stats for reference
    p_param = 2 * sp_stats.t.sf(np.abs(t_obs), df=df_resid)

    return t_obs, beta_obs, p_param, df_resid, cluster_results, obs_clusters


def prepare_data(disp, sessions, clinical, psych_subj, etiv_df):
    """Merge everything, select first visit per subject."""
    merged = sessions.reset_index().merge(clinical, on=["sub", "ses"])
    merged = merged.merge(psych_subj, on="sub", how="left")
    merged = merged.merge(etiv_df, on=["sub", "ses"], how="left")

    # First visit per subject
    first_idx = merged.groupby("sub")["age"].idxmin()
    first = merged.loc[first_idx].reset_index(drop=True)

    # Attach eTIV (use first non-NaN across sessions if first-visit is missing)
    for i, row in first.iterrows():
        if pd.isna(row["measure_eTIV"]):
            sub_rows = merged[merged["sub"] == row["sub"]]
            valid = sub_rows["measure_eTIV"].dropna()
            if len(valid) > 0:
                first.at[i, "measure_eTIV"] = valid.iloc[0]

    # Drop missing eTIV
    has_etiv = first["measure_eTIV"].notna()
    first = first[has_etiv].reset_index(drop=True)

    row_indices = first["index"].to_numpy()
    Y_all = disp[row_indices]
    return Y_all, first


def run_contrast(tag, Y, meta, group_col, adj, n_perm, rng, hemi, n_vert,
                 vol_cols=None):
    """Run one contrast with cluster permutation."""
    required = [group_col, "measure_eTIV"]
    if vol_cols:
        required += vol_cols
    keep = meta[required].notna().all(axis=1)
    Y_k = Y[keep.to_numpy()]
    meta_k = meta[keep].reset_index(drop=True)

    group = meta_k[group_col].astype(float).to_numpy()
    age = meta_k["age"].to_numpy()
    sex = pd.Categorical(meta_k["sex"]).codes.astype(float)
    etiv = meta_k["measure_eTIV"].to_numpy()
    etiv = (etiv - etiv.mean()) / etiv.std()

    extra_covs = None
    if vol_cols:
        vols = meta_k[vol_cols].to_numpy(dtype=np.float64)
        extra_covs = (vols - vols.mean(axis=0)) / vols.std(axis=0)

    n0 = int((group == 0).sum())
    n1 = int((group == 1).sum())
    print(f"    {tag}: n={len(group)} ({n0}/{n1})"
          + (f", extra covariates: {vol_cols}" if vol_cols else ""))

    if n0 < 5 or n1 < 5:
        print(f"      too small, skipping")
        return None, None, None

    t_obs, beta, p_param, df_resid, cluster_results, obs_clusters = \
        cluster_permutation_test(Y_k, group, age, sex, etiv, adj,
                                 n_perm, rng, CFTS, extra_covs)

    cov_label = "age, sex, eTIV" + (f", {', '.join(vol_cols)}" if vol_cols else "")
    # Print and save cluster tables
    lines = [f"Contrast: {tag} ({hemi.upper()})",
             f"N = {len(group)} ({n0} vs {n1})",
             f"Covariates: {cov_label}",
             f"Permutations: {n_perm}", ""]

    for cft_name, res in cluster_results.items():
        lines.append(f"--- {cft_name} (t threshold = {res['t_threshold']:.3f}, "
                     f"null 95th cluster size = {res['null_95th']:.0f}) ---")
        sig_count = sum(1 for c in res["clusters"] if c["significant"])
        sig_verts = sum(c["size"] for c in res["clusters"] if c["significant"])
        lines.append(f"  Significant clusters: {sig_count}, "
                     f"total vertices: {sig_verts}")
        for c in res["clusters"][:15]:
            marker = " *" if c["significant"] else ""
            d = "+" if c["direction"] == "pos" else "-"
            lines.append(f"  cluster {c['cluster_id']:3d} ({d}): "
                         f"size={c['size']:5d}, p={c['p_cluster']:.4f}, "
                         f"peak t={c['peak_t']:.3f}, "
                         f"mean t={c['mean_t']:.3f}{marker}")
        if len(res["clusters"]) > 15:
            lines.append(f"  ... and {len(res['clusters'])-15} smaller clusters")
        lines.append("")

    report = "\n".join(lines)
    print(report)
    vol_suffix = "_volcov" if vol_cols else ""
    with open(OUT_DIR / f"cluster_results_{PRIMARY}_{tag}{vol_suffix}_{hemi}.txt", "w") as f:
        f.write(report)

    # Build per-vertex cluster label map (for the primary CFT = cft01)
    cluster_label = np.zeros(n_vert, dtype=np.float32)
    sig_mask = np.zeros(n_vert, dtype=bool)
    for c in cluster_results["cft01"]["clusters"]:
        if c["significant"]:
            _sign, cl_verts = obs_clusters["cft01"][c["cluster_id"] - 1]
            cluster_label[cl_verts] = float(c["cluster_id"])
            sig_mask[cl_verts] = True

    # Save vertex-wise stats
    pd.DataFrame({
        "vertex": np.arange(1, n_vert + 1),
        "beta": beta,
        "t_stat": t_obs,
        "p_param": p_param,
        "cluster_id_cft01": cluster_label.astype(int),
        "sig_cluster_cft01": sig_mask.astype(int),
    }).to_csv(OUT_DIR / f"{PRIMARY}_vertex_stats_{tag}{vol_suffix}_{hemi}.csv", index=False)

    return sig_mask, t_obs, cluster_results


VOL_COLS = {
    "lh": ["subcort_Left-Putamen",  "cort_lh_insula"],
    "rh": ["subcort_Right-Putamen", "cort_rh_insula"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--volume-covariates", action="store_true",
                    help="Add ipsilateral putamen + insula volume as covariates")
    args = ap.parse_args()

    OUT_DIR.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(args.seed)

    clinical = pd.read_csv(REPO / "clinical_metadata.csv")
    psych_raw = pd.read_csv(Path("/Users/aaronalthauser/MRI_local/myMixedModelsTrajectories/Psychose_lifetime_table.csv"))
    psych_raw["sub"] = "sub-" + psych_raw["sub"].astype(str)
    psych_subj = psych_raw[["sub", PRIMARY]]

    vol_load_cols = (list(VOL_COLS["lh"]) + list(VOL_COLS["rh"])
                     if args.volume_covariates else [])
    etiv_df = pd.read_csv(FS_VOL_FP,
                          usecols=["subject", "session", "measure_eTIV"] + vol_load_cols,
                          low_memory=False)
    etiv_df = etiv_df.rename(columns={"subject": "sub", "session": "ses"})

    for hemi in HEMIS:
        print(f"\n{'='*60}")
        print(f"  {hemi.upper()}")
        print(f"{'='*60}")

        disp = np.load(SHAPE_DIR / f"disp_{hemi}.npy")
        sessions = pd.read_csv(SHAPE_DIR / f"sessions_{hemi}.csv")
        mesh_fp = SHAPE_DIR / f"mean_surface_{hemi}.vtk"
        v_mesh, faces = read_vtk_polydata(mesh_fp)
        n_vert = disp.shape[1]
        adj = build_adjacency(faces, n_vert)

        Y_all, first = prepare_data(
            disp, sessions, clinical, psych_subj, etiv_df)

        vol_cols = VOL_COLS[hemi] if args.volume_covariates else None

        # ── HC vs 22q ──
        first_hc = first.copy()
        first_hc["_hc22q"] = (first_hc["group"] == "22q").astype(float)
        sig_hc, t_hc, cr_hc = run_contrast(
            "first_hc22q", Y_all, first_hc, "_hc22q",
            adj, args.n_perm, rng, hemi, n_vert, vol_cols=vol_cols)

        # ── Within-22q psychosis ──
        mask_22q = first["group"] == "22q"
        Y_22q = Y_all[mask_22q.to_numpy()]
        meta_22q = first[mask_22q].copy()

        sig_ps, t_ps, cr_ps = run_contrast(
            f"first_{PRIMARY}", Y_22q, meta_22q, PRIMARY,
            adj, args.n_perm, rng, hemi, n_vert, vol_cols=vol_cols)

        # ── Cluster VTK ──
        scalars = [("t_hc22q", t_hc.astype(np.float32) if t_hc is not None
                     else np.zeros(n_vert, dtype=np.float32))]
        if sig_hc is not None:
            scalars.append(("sig_hc22q_cft01",
                            sig_hc.astype(np.float32)))
        if t_ps is not None:
            scalars.append(("t_psychosis", t_ps.astype(np.float32)))
        if sig_ps is not None:
            scalars.append(("sig_psychosis_cft01",
                            sig_ps.astype(np.float32)))

        write_vtk_scalars(
            OUT_DIR / f"{PRIMARY}_mean_surface_{hemi}_clusters.vtk",
            v_mesh, faces, scalars)

        # ── Zone decomposition from cluster-corrected results ──
        if sig_hc is not None and sig_ps is not None:
            zone = np.zeros(n_vert, dtype=np.float32)
            zone[sig_hc & ~sig_ps] = 1.0
            zone[~sig_hc & sig_ps] = 2.0
            zone[sig_hc & sig_ps]  = 3.0

            zone_scalars = [
                ("zone", zone),
                ("t_hc22q", t_hc.astype(np.float32)),
                ("t_psychosis", t_ps.astype(np.float32)),
            ]
            write_vtk_scalars(
                OUT_DIR / f"{PRIMARY}_mean_surface_{hemi}_zones_cluster.vtk",
                v_mesh, faces, zone_scalars)

            n0 = int((zone == 0).sum())
            n1 = int((zone == 1).sum())
            n2 = int((zone == 2).sum())
            n3 = int((zone == 3).sum())
            print(f"\n  Zone decomposition ({hemi.upper()}, cluster-corrected):")
            print(f"    Zone 0 (neither):        {n0} ({100*n0/n_vert:.1f}%)")
            print(f"    Zone 1 (22q only):       {n1} ({100*n1/n_vert:.1f}%)")
            print(f"    Zone 2 (psychosis only): {n2} ({100*n2/n_vert:.1f}%)")
            print(f"    Zone 3 (conjunction):    {n3} ({100*n3/n_vert:.1f}%)")

    print(f"\n{'='*60}")
    print(f"Done. Results in {OUT_DIR}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
