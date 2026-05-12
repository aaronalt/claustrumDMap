"""
Mediation analysis: does cognition explain the psychosis-shape relationship?

Within 22q, compares:
  Model A: displacement ~ psychosis + age + sex + eTIV              (original)
  Model B: displacement ~ psychosis + DigitSpan + age + sex + eTIV  (+ working memory)
  Model C: displacement ~ psychosis + CPT_d + age + sex + eTIV      (+ attention)
  Model D: displacement ~ psychosis + DigitSpan + CPT_d + age + sex + eTIV (+ both)

If psychosis clusters shrink/disappear in B/C/D → cognition mediates.
If they survive → independent paths to psychosis and cognition.

Uses cluster-based permutation with pos/neg separation.
First visit per subject, listwise deletion.

Outputs to ../shape_features/cognitive/mediation/:
  cluster_results_psychosis_{model}_{hemi}.txt
  vertex_stats_psychosis_{model}_{hemi}.csv
  mean_surface_{hemi}_mediation.vtk  — sig masks from all models for comparison
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats as sp_stats

REPO      = Path(__file__).resolve().parent.parent.parent
SHAPE_DIR = REPO / "shape_features"
OUT_DIR   = SHAPE_DIR / "cognitive" / "mediation"
HEMIS     = ["lh", "rh"]

COG_FP    = Path("/Users/aaronalthauser/MRI_local/myMixedModelsTrajectories/"
                 "all_fs_volumes_cognitive.csv")
FS_VOL_FP = Path("/Users/aaronalthauser/MRI_local/myMixedModelsTrajectories/"
                 "all_fs_volumes.csv")
PRIMARY   = "schizo_or_psychose"

CFTS = {
    "cft01":  0.01,
    "cft001": 0.001,
}

# Models: name → list of cognitive covariates to add
MODELS = {
    "base":        [],
    "digitspan":   ["exec_DigitSpRA"],
    "digitspan_DO":         ["exec_DigitSpRA_DO"],    
    "digitspan_IO":         ["exec_DigitSpRA_IO"],
    "both":        ["exec_DigitSpRA_DO", "exec_DigitSpRA_IO"],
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
        fh.write("claustrum psychosis mediation\n")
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


def vectorized_ols_t(Y, X, col_of_interest=1):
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


def cluster_permutation_test(Y, X, col_of_interest, adj, n_perm, rng):
    t_obs, beta_obs, df_resid = vectorized_ols_t(Y, X, col_of_interest)

    t_thresholds = {
        name: sp_stats.t.ppf(1 - p / 2, df=df_resid)
        for name, p in CFTS.items()
    }

    obs_clusters = {}
    for name, t_thresh in t_thresholds.items():
        pos_cl = [("pos", c) for c in find_clusters(t_obs > t_thresh, adj)]
        neg_cl = [("neg", c) for c in find_clusters(t_obs < -t_thresh, adj)]
        all_cl = pos_cl + neg_cl
        all_cl.sort(key=lambda x: len(x[1]), reverse=True)
        obs_clusters[name] = all_cl

    null_max = {name: np.zeros(n_perm) for name in t_thresholds}
    X_perm = X.copy()
    for i in range(n_perm):
        X_perm[:, col_of_interest] = rng.permutation(X[:, col_of_interest])
        t_perm, _, _ = vectorized_ols_t(Y, X_perm, col_of_interest)
        for name, t_thresh in t_thresholds.items():
            null_max[name][i] = max_cluster_size(t_perm, t_thresh, adj)
        if (i + 1) % 500 == 0:
            print(f"        perm {i+1}/{n_perm}", flush=True)

    cluster_results = {}
    for name in t_thresholds:
        crit_95 = np.percentile(null_max[name], 95)
        results = []
        for j, (sign, cl) in enumerate(obs_clusters[name]):
            cl_size = len(cl)
            cl_p = (null_max[name] >= cl_size).sum() / n_perm
            results.append({
                "cluster_id": j + 1,
                "size": cl_size,
                "p_cluster": cl_p,
                "significant": cl_p < 0.05,
                "mean_t": t_obs[cl].mean(),
                "peak_t": t_obs[cl][np.argmax(np.abs(t_obs[cl]))],
                "direction": sign,
            })
        cluster_results[name] = {
            "clusters": results,
            "null_95th": crit_95,
            "t_threshold": t_thresholds[name],
        }

    p_param = 2 * sp_stats.t.sf(np.abs(t_obs), df=df_resid)
    return t_obs, beta_obs, p_param, df_resid, cluster_results, obs_clusters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    OUT_DIR.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(args.seed)

    clinical = pd.read_csv(REPO / "clinical_metadata.csv")
    psych_raw = pd.read_csv(REPO / "ef_histograms_with_psychose.csv")
    psych_subj = psych_raw.groupby("subject").first().reset_index()
    psych_subj = psych_subj[["subject", PRIMARY]].rename(
        columns={"subject": "sub"})

    cog_raw = pd.read_csv(COG_FP, usecols=[
        "subject", "session", "exec_DigitSpRA", "exec_CPT_Dval"],
        low_memory=False)
    cog_raw = cog_raw.rename(columns={"subject": "sub", "session": "ses"})

    etiv_df = pd.read_csv(FS_VOL_FP,
                          usecols=["subject", "session", "measure_eTIV"])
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

        # Merge everything
        merged = sessions.reset_index().merge(clinical, on=["sub", "ses"])
        merged = merged.merge(psych_subj, on="sub", how="left")
        merged = merged.merge(cog_raw, on=["sub", "ses"], how="left")
        merged = merged.merge(etiv_df, on=["sub", "ses"], how="left")

        # First visit per subject
        first_idx = merged.groupby("sub")["age"].idxmin()
        first = merged.loc[first_idx].reset_index(drop=True)

        # Fill eTIV from other sessions if missing
        for i, row in first.iterrows():
            if pd.isna(row["measure_eTIV"]):
                sub_rows = merged[merged["sub"] == row["sub"]]
                valid = sub_rows["measure_eTIV"].dropna()
                if len(valid) > 0:
                    first.at[i, "measure_eTIV"] = valid.iloc[0]

        # Within 22q only
        mask_22q = first["group"] == "22q"
        first_22q = first[mask_22q].copy()
        row_indices = first_22q["index"].to_numpy()
        Y_22q = disp[row_indices]

        vtk_scalars = []

        for model_name, cog_covs in MODELS.items():
            print(f"\n  ── Model: {model_name} ──")

            # Require psychosis, age, sex, eTIV + any cog covariates
            needed = [PRIMARY, "age", "sex", "measure_eTIV"] + cog_covs
            keep = first_22q[needed].notna().all(axis=1)
            Y_k = Y_22q[keep.to_numpy()]
            meta_k = first_22q[keep].reset_index(drop=True)

            n = len(meta_k)
            psychosis = meta_k[PRIMARY].astype(np.float64).to_numpy()
            age = meta_k["age"].to_numpy(dtype=np.float64)
            sex = pd.Categorical(meta_k["sex"]).codes.astype(np.float64)
            etiv = meta_k["measure_eTIV"].to_numpy(dtype=np.float64)
            etiv_z = (etiv - etiv.mean()) / etiv.std()

            # Build design: intercept, psychosis (col 1), [cog covs], age, sex, eTIV
            cols = [np.ones(n), psychosis]
            cov_names = ["age", "sex", "eTIV"]
            for cc in cog_covs:
                vals = meta_k[cc].to_numpy(dtype=np.float64)
                vals_z = (vals - vals.mean()) / vals.std()
                cols.append(vals_z)
                cov_names.append(cc)
            cols.extend([age, sex, etiv_z])
            X = np.column_stack(cols)

            n0 = int((psychosis == 0).sum())
            n1 = int((psychosis == 1).sum())
            print(f"    n={n} ({n0} vs {n1}), covariates: {', '.join(cov_names)}")

            t_obs, beta, p_param, df_resid, cluster_results, obs_clusters = \
                cluster_permutation_test(Y_k, X, col_of_interest=1,
                                         adj=adj, n_perm=args.n_perm, rng=rng)

            # Report
            lines = [
                f"Contrast: psychosis ({model_name}) ({hemi.upper()})",
                f"N = {n} ({n0} vs {n1})",
                f"Predictor: {PRIMARY}, covarying {', '.join(cov_names)}",
                f"Permutations: {args.n_perm}", ""]

            for cft_name, res in cluster_results.items():
                lines.append(
                    f"--- {cft_name} (t threshold = {res['t_threshold']:.3f}, "
                    f"null 95th cluster size = {res['null_95th']:.0f}) ---")
                sig_count = sum(1 for c in res["clusters"] if c["significant"])
                sig_verts = sum(c["size"] for c in res["clusters"]
                                if c["significant"])
                lines.append(f"  Significant clusters: {sig_count}, "
                             f"total vertices: {sig_verts}")
                for c in res["clusters"][:15]:
                    marker = " *" if c["significant"] else ""
                    d = "+" if c["direction"] == "pos" else "-"
                    lines.append(
                        f"  cluster {c['cluster_id']:3d} ({d}): "
                        f"size={c['size']:5d}, p={c['p_cluster']:.4f}, "
                        f"peak t={c['peak_t']:.3f}, "
                        f"mean t={c['mean_t']:.3f}{marker}")
                if len(res["clusters"]) > 15:
                    lines.append(
                        f"  ... and {len(res['clusters'])-15} smaller clusters")
                lines.append("")

            report = "\n".join(lines)
            print(report)
            with open(OUT_DIR / f"cluster_results_psychosis_{model_name}_{hemi}.txt",
                      "w") as f:
                f.write(report)

            # Sig mask
            sig_mask = np.zeros(n_vert, dtype=bool)
            cluster_label = np.zeros(n_vert, dtype=np.float32)
            for c in cluster_results["cft01"]["clusters"]:
                if c["significant"]:
                    _sign, cl_verts = obs_clusters["cft01"][c["cluster_id"] - 1]
                    cluster_label[cl_verts] = float(c["cluster_id"])
                    sig_mask[cl_verts] = True

            pd.DataFrame({
                "vertex": np.arange(1, n_vert + 1),
                "beta": beta,
                "t_stat": t_obs,
                "p_param": p_param,
                "cluster_id_cft01": cluster_label.astype(int),
                "sig_cluster_cft01": sig_mask.astype(int),
            }).to_csv(
                OUT_DIR / f"vertex_stats_psychosis_{model_name}_{hemi}.csv",
                index=False)

            vtk_scalars.append(
                (f"t_psychosis_{model_name}", t_obs.astype(np.float32)))
            vtk_scalars.append(
                (f"sig_{model_name}", sig_mask.astype(np.float32)))

        # Comparison VTK
        write_vtk_scalars(
            OUT_DIR / f"mean_surface_{hemi}_mediation.vtk",
            v_mesh, faces, vtk_scalars)

        # Print comparison summary
        print(f"\n  ── Mediation summary ({hemi.upper()}) ──")
        for model_name in MODELS:
            fp = OUT_DIR / f"vertex_stats_psychosis_{model_name}_{hemi}.csv"
            df = pd.read_csv(fp)
            n_sig = int(df["sig_cluster_cft01"].sum())
            print(f"    {model_name:12s}: {n_sig:5d} sig vertices (cft01)")

    print(f"\n{'='*60}")
    print(f"Done. Results in {OUT_DIR}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
