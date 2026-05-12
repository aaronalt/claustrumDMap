"""
Vertex-wise correlation of claustrum shape with cognitive scores.

For each cognitive measure, at each vertex:
  displacement ~ cog_score + age + sex + eTIV       (within 22q)
  displacement ~ cog_score + group + age + sex + eTIV (full sample)

Cluster-based permutation testing (pos/neg separated).
First visit per subject, listwise deletion for missing cog data.

Cognitive measures:
  VIQ_SC          — Verbal IQ (scaled score)
  FSIQ_SC         — Full-Scale IQ
  exec_STRO_CW    — Stroop Color-Word (executive function / interference)

Outputs to ../shape_features/cognitive/:
  cluster_results_{measure}_{sample}_{hemi}.txt
  vertex_stats_{measure}_{sample}_{hemi}.csv
  mean_surface_{hemi}_cog_{measure}_{sample}.vtk

Usage:
  python vertex_tests_cognitive.py [--n-perm 5000] [--measures VIQ_SC FSIQ_SC exec_STRO_CW]
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats as sp_stats

REPO      = Path(__file__).resolve().parent.parent.parent
SHAPE_DIR = REPO / "shape_features"
OUT_DIR   = SHAPE_DIR / "cognitive"
HEMIS     = ["lh", "rh"]

COG_FP    = Path("/Users/aaronalthauser/MRI_local/myMixedModelsTrajectories/"
                 "all_fs_volumes_cognitive.csv")

DEFAULT_MEASURES = ["exec_DigitSpRA", "exec_DigitSpRA_DO", "exec_DigitSpRA_IO"]

CFTS = {
    "cft01":  0.01,
    "cft001": 0.001,
}


# ── VTK I/O ─────────────────────────────────────────────────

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
        fh.write("claustrum cognitive correlation\n")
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


# ── Mesh helpers ─────────────────────────────────────────────

def build_adjacency(faces, n_vert):
    adj = [set() for _ in range(n_vert)]
    for f in faces:
        adj[f[0]].update([f[1], f[2]])
        adj[f[1]].update([f[0], f[2]])
        adj[f[2]].update([f[0], f[1]])
    return adj


def find_clusters(sig_mask, adj):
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
    best = 0
    for sign_mask in [t_map > t_thresh, t_map < -t_thresh]:
        if not sign_mask.any():
            continue
        clusters = find_clusters(sign_mask, adj)
        if clusters:
            best = max(best, len(clusters[0]))
    return best


# ── OLS ──────────────────────────────────────────────────────

def vectorized_ols_t(Y, cov_matrix, col_of_interest=1):
    """Vectorized OLS returning t-stat for column `col_of_interest`.
    cov_matrix: (n, p) design matrix with intercept already included.
    """
    X = cov_matrix.astype(np.float64)
    n, p = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    H = XtX_inv @ X.T
    beta = H @ Y
    resid = Y - X @ beta
    rss = (resid ** 2).sum(axis=0)
    df_resid = n - p
    sigma2 = rss / df_resid
    se = np.sqrt(sigma2 * XtX_inv[col_of_interest, col_of_interest])
    t = beta[col_of_interest] / se
    return t, beta[col_of_interest], df_resid


# ── Cluster permutation ─────────────────────────────────────

def cluster_permutation_test(Y, design_matrix, col_of_interest,
                             adj, n_perm, rng, cft_p_values):
    """Cluster-based permutation for a continuous predictor.

    Permutation strategy: permute the cognitive score column (Freedman-Lane
    style simplified — shuffle the predictor, keep covariates fixed).
    """
    t_obs, beta_obs, df_resid = vectorized_ols_t(
        Y, design_matrix, col_of_interest)

    t_thresholds = {
        name: sp_stats.t.ppf(1 - p / 2, df=df_resid)
        for name, p in cft_p_values.items()
    }

    # Observed clusters (pos/neg separate)
    obs_clusters = {}
    for name, t_thresh in t_thresholds.items():
        pos_cl = [("pos", c) for c in find_clusters(t_obs > t_thresh, adj)]
        neg_cl = [("neg", c) for c in find_clusters(t_obs < -t_thresh, adj)]
        all_cl = pos_cl + neg_cl
        all_cl.sort(key=lambda x: len(x[1]), reverse=True)
        obs_clusters[name] = all_cl

    # Null distribution
    null_max = {name: np.zeros(n_perm) for name in t_thresholds}
    X_perm = design_matrix.copy()
    for i in range(n_perm):
        X_perm[:, col_of_interest] = rng.permutation(
            design_matrix[:, col_of_interest])
        t_perm, _, _ = vectorized_ols_t(Y, X_perm, col_of_interest)
        for name, t_thresh in t_thresholds.items():
            null_max[name][i] = max_cluster_size(t_perm, t_thresh, adj)
        if (i + 1) % 500 == 0:
            print(f"        perm {i+1}/{n_perm}", flush=True)

    # Cluster p-values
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

    p_param = 2 * sp_stats.t.sf(np.abs(t_obs), df=df_resid)
    return t_obs, beta_obs, p_param, df_resid, cluster_results, obs_clusters


# ── Data preparation ─────────────────────────────────────────

def prepare_data(disp, sessions, clinical, cog_df):
    """Merge shape + clinical + cognitive, select first visit per subject."""
    merged = sessions.reset_index().merge(clinical, on=["sub", "ses"])
    merged = merged.merge(cog_df, on=["sub", "ses"], how="left")

    # First visit per subject
    first_idx = merged.groupby("sub")["age"].idxmin()
    first = merged.loc[first_idx].reset_index(drop=True)

    row_indices = first["index"].to_numpy()
    Y_all = disp[row_indices]
    return Y_all, first


# ── Run one contrast ─────────────────────────────────────────

def run_contrast(tag, Y, meta, cog_col, include_group, adj, n_perm, rng,
                 hemi, n_vert, sample_label_override=None):
    """Vertex-wise regression of displacement on a continuous cognitive score."""
    # Required columns
    needed = [cog_col, "age", "sex", "measure_eTIV"]
    if include_group:
        needed.append("_group01")
    keep = meta[needed].notna().all(axis=1)
    Y_k = Y[keep.to_numpy()]
    meta_k = meta[keep].reset_index(drop=True)

    n = len(meta_k)
    cog = meta_k[cog_col].to_numpy(dtype=np.float64)
    cog_z = (cog - cog.mean()) / cog.std()
    age = meta_k["age"].to_numpy(dtype=np.float64)
    sex = pd.Categorical(meta_k["sex"]).codes.astype(np.float64)
    etiv = meta_k["measure_eTIV"].to_numpy(dtype=np.float64)
    etiv_z = (etiv - etiv.mean()) / etiv.std()

    # Design matrix: intercept, cog (col 1 = predictor of interest), covariates
    if include_group:
        group = meta_k["_group01"].to_numpy(dtype=np.float64)
        X = np.column_stack([np.ones(n), cog_z, group, age, sex, etiv_z])
        sample_label = "all"
    else:
        X = np.column_stack([np.ones(n), cog_z, age, sex, etiv_z])
        sample_label = sample_label_override if sample_label_override else "22q"

    print(f"    {tag} ({sample_label}): n={n}, "
          f"{cog_col} range=[{cog.min():.0f}, {cog.max():.0f}]")

    if n < 20:
        print(f"      too few subjects, skipping")
        return None, None, None

    t_obs, beta, p_param, df_resid, cluster_results, obs_clusters = \
        cluster_permutation_test(Y_k, X, col_of_interest=1,
                                 adj=adj, n_perm=n_perm, rng=rng,
                                 cft_p_values=CFTS)

    # Report
    lines = [f"Contrast: {tag} ({hemi.upper()}, {sample_label})",
             f"N = {n}",
             f"Predictor: {cog_col} (z-scored), covarying age, sex, eTIV"
             + (", group" if include_group else ""),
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

    out_tag = f"{cog_col}_{sample_label}"
    with open(OUT_DIR / f"cluster_results_{out_tag}_{hemi}.txt", "w") as f:
        f.write(report)

    # Build cluster label map (cft01)
    cluster_label = np.zeros(n_vert, dtype=np.float32)
    sig_mask = np.zeros(n_vert, dtype=bool)
    for c in cluster_results["cft01"]["clusters"]:
        if c["significant"]:
            _sign, cl_verts = obs_clusters["cft01"][c["cluster_id"] - 1]
            cluster_label[cl_verts] = float(c["cluster_id"])
            sig_mask[cl_verts] = True

    # Save vertex stats
    pd.DataFrame({
        "vertex": np.arange(1, n_vert + 1),
        "beta": beta,
        "t_stat": t_obs,
        "p_param": p_param,
        "cluster_id_cft01": cluster_label.astype(int),
        "sig_cluster_cft01": sig_mask.astype(int),
    }).to_csv(OUT_DIR / f"vertex_stats_{out_tag}_{hemi}.csv", index=False)

    # VTK
    scalars = [
        (f"t_{cog_col}", t_obs.astype(np.float32)),
        (f"beta_{cog_col}", beta.astype(np.float32)),
        (f"sig_cft01", sig_mask.astype(np.float32)),
        (f"cluster_id", cluster_label),
    ]
    write_vtk_scalars(
        OUT_DIR / f"mean_surface_{hemi}_cog_{out_tag}.vtk",
        *read_vtk_polydata(SHAPE_DIR / f"mean_surface_{hemi}.vtk"),
        scalars)

    return sig_mask, t_obs, cluster_results


# ── Main ─────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--measures", nargs="+", default=DEFAULT_MEASURES)
    ap.add_argument("--group-only", choices=["22q", "HC"], default=None,
                    help="If set, run only this group (skips dual 22q + full-sample default)")
    args = ap.parse_args()

    OUT_DIR.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(args.seed)

    clinical = pd.read_csv(REPO / "clinical_metadata.csv")
    cog_raw = pd.read_csv(COG_FP, usecols=[
        "subject", "session", "measure_eTIV"] + args.measures)
    cog_raw = cog_raw.rename(columns={"subject": "sub", "session": "ses"})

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

        Y_all, first = prepare_data(disp, sessions, clinical, cog_raw)

        # Add binary group column for full-sample models
        first["_group01"] = (first["group"] == "22q").astype(float)

        for measure in args.measures:
            print(f"\n  ── {measure} ──")

            if args.group_only is not None:
                mask = first["group"] == args.group_only
                Y_grp = Y_all[mask.to_numpy()]
                meta_grp = first[mask].copy()
                run_contrast(measure, Y_grp, meta_grp, measure,
                             include_group=False,
                             adj=adj, n_perm=args.n_perm, rng=rng,
                             hemi=hemi, n_vert=n_vert,
                             sample_label_override=args.group_only.lower())
            else:
                # 1) Within 22q only
                mask_22q = first["group"] == "22q"
                Y_22q = Y_all[mask_22q.to_numpy()]
                meta_22q = first[mask_22q].copy()
                run_contrast(measure, Y_22q, meta_22q, measure,
                             include_group=False,
                             adj=adj, n_perm=args.n_perm, rng=rng,
                             hemi=hemi, n_vert=n_vert)

                # 2) Full sample (HC + 22q), controlling for group
                run_contrast(measure, Y_all, first, measure,
                             include_group=True,
                             adj=adj, n_perm=args.n_perm, rng=rng,
                             hemi=hemi, n_vert=n_vert)

    print(f"\n{'='*60}")
    print(f"Done. Results in {OUT_DIR}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
