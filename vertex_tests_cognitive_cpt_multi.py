"""
Test whether digit span (Total, IO, DO) associations with claustrum displacement
hold when various CPT scores are added as covariates.

Loops over multiple CPT covariates (default: Dval, Cval, Oval, Hval, Vval).
Per CPT covariate, runs two modes (matched N) so any difference between
modes isolates the effect of the CPT covariate, not sample size:
  subsample : displacement ~ DigitSpRA + FSIQ + age + sex + eTIV
  cptcovar  : displacement ~ DigitSpRA + FSIQ + <CPT> + age + sex + eTIV

Both modes restrict to subjects with non-null <CPT> score.

Outputs to ../shape_features/cognitive/ with suffix:
  _cpt<Score>_subsample / _cpt<Score>_covar  (Score = Dval, Cval, etc.)

Usage:
  python vertex_tests_cognitive_cpt_multi.py
  python vertex_tests_cognitive_cpt_multi.py --cpt-cols exec_CPT_Cval exec_CPT_Oval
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

COG_FP = Path("/Users/aaronalthauser/MRI_local/myMixedModelsTrajectories/"
              "all_fs_volumes_cognitive.csv")

DEFAULT_MEASURES = ["exec_DigitSpRA", "exec_DigitSpRA_DO", "exec_DigitSpRA_IO"]
DEFAULT_CPT_COLS = ["exec_CPT_Dval", "exec_CPT_Cval", "exec_CPT_Oval",
                    "exec_CPT_Hval", "exec_CPT_Vval"]

VOL_COLS = {
    "lh": ["subcort_Left-Putamen",  "cort_lh_insula"],
    "rh": ["subcort_Right-Putamen", "cort_rh_insula"],
}

CFTS = {"cft01": 0.01, "cft001": 0.001}


# ── VTK I/O ──────────────────────────────────────────────────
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
    n_pts, n_poly = v.shape[0], f.shape[0]
    with open(path, "w") as fh:
        fh.write("# vtk DataFile Version 2.0\nclaustrum cpt covariate\nASCII\n")
        fh.write("DATASET POLYDATA\n")
        fh.write(f"POINTS {n_pts} float\n")
        for p in v:
            fh.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
        fh.write(f"POLYGONS {n_poly} {n_poly * 4}\n")
        for t in f:
            fh.write(f"3 {t[0]} {t[1]} {t[2]}\n")
        fh.write(f"\nPOINT_DATA {n_pts}\n")
        for name, arr in scalars:
            fh.write(f"SCALARS {name} float 1\nLOOKUP_TABLE default\n")
            for x in arr:
                fh.write(f"{float(x):.6g}\n")


# ── Mesh helpers ──────────────────────────────────────────────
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
        cluster, stack = [], [seed]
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
def vectorized_ols_t(Y, X, col_of_interest=1):
    X = X.astype(np.float64)
    n, p = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = (XtX_inv @ X.T) @ Y
    resid = Y - X @ beta
    sigma2 = (resid ** 2).sum(axis=0) / (n - p)
    se = np.sqrt(sigma2 * XtX_inv[col_of_interest, col_of_interest])
    t = beta[col_of_interest] / se
    return t, beta[col_of_interest], n - p


# ── Cluster permutation ───────────────────────────────────────
def cluster_permutation_test(Y, X, col_of_interest, adj, n_perm, rng, cft_p_values):
    t_obs, beta_obs, df_resid = vectorized_ols_t(Y, X, col_of_interest)
    t_thresholds = {
        name: sp_stats.t.ppf(1 - p / 2, df=df_resid)
        for name, p in cft_p_values.items()
    }

    obs_clusters = {}
    for name, t_thresh in t_thresholds.items():
        pos_cl = [("pos", c) for c in find_clusters(t_obs > t_thresh, adj)]
        neg_cl = [("neg", c) for c in find_clusters(t_obs < -t_thresh, adj)]
        all_cl = sorted(pos_cl + neg_cl, key=lambda x: len(x[1]), reverse=True)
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
            cl_p = (null_max[name] >= len(cl)).sum() / n_perm
            results.append({
                "cluster_id": j + 1, "size": len(cl), "p_cluster": cl_p,
                "significant": cl_p < 0.05,
                "mean_t": t_obs[cl].mean(),
                "peak_t": t_obs[cl][np.argmax(np.abs(t_obs[cl]))],
                "direction": sign,
            })
        cluster_results[name] = {"clusters": results, "null_95th": crit_95,
                                  "t_threshold": t_thresholds[name]}

    p_param = 2 * sp_stats.t.sf(np.abs(t_obs), df=df_resid)
    return t_obs, beta_obs, p_param, df_resid, cluster_results, obs_clusters


# ── Data preparation ──────────────────────────────────────────
def prepare_data(disp, sessions, clinical, cog_df):
    merged = sessions.reset_index().merge(clinical, on=["sub", "ses"])
    merged = merged.merge(cog_df, on=["sub", "ses"], how="left")
    first_idx = merged.groupby("sub")["age"].idxmin()
    first = merged.loc[first_idx].reset_index(drop=True)
    return disp[first["index"].to_numpy()], first


def cpt_short_name(cpt_col):
    """exec_CPT_Dval -> Dval"""
    return cpt_col.split("_")[-1]


# ── Run one contrast ──────────────────────────────────────────
def run_contrast(tag, Y, meta, cog_col, cpt_col, adj, n_perm, rng,
                 hemi, n_vert, mode, group_label,
                 iq_col="FSIQ_SC", vol_cols=None):
    needed = [cog_col, iq_col, cpt_col, "age", "sex", "measure_eTIV"]
    if vol_cols:
        needed += vol_cols
    keep = meta[needed].notna().all(axis=1)
    Y_k = Y[keep.to_numpy()]
    meta_k = meta[keep].reset_index(drop=True)

    n = len(meta_k)
    if n < 20:
        print(f"      too few subjects ({n}), skipping")
        return None

    cog   = meta_k[cog_col].to_numpy(dtype=np.float64)
    cog_z = (cog - cog.mean()) / cog.std()
    iq    = meta_k[iq_col].to_numpy(dtype=np.float64)
    iq_z  = (iq - iq.mean()) / iq.std()
    cpt   = meta_k[cpt_col].to_numpy(dtype=np.float64)
    cpt_z = (cpt - cpt.mean()) / cpt.std()
    age   = meta_k["age"].to_numpy(dtype=np.float64)
    sex   = pd.Categorical(meta_k["sex"]).codes.astype(np.float64)
    etiv  = meta_k["measure_eTIV"].to_numpy(dtype=np.float64)
    etiv_z = (etiv - etiv.mean()) / etiv.std()

    iq_short = "VIQ" if iq_col == "VIQ_SC" else "FSIQ"
    cpt_short = cpt_short_name(cpt_col)
    if mode == "subsample":
        cols = [np.ones(n), cog_z, iq_z, age, sex, etiv_z]
        model_str = f"{cog_col} + {iq_short} + age + sex + eTIV"
        suffix = f"cpt{cpt_short}_subsample"
    elif mode == "cptcovar":
        cols = [np.ones(n), cog_z, iq_z, cpt_z, age, sex, etiv_z]
        model_str = f"{cog_col} + {iq_short} + {cpt_col} + age + sex + eTIV"
        suffix = f"cpt{cpt_short}_covar"
    else:
        raise ValueError(f"unknown mode: {mode}")

    if vol_cols:
        vols = meta_k[vol_cols].to_numpy(dtype=np.float64)
        vols_z = (vols - vols.mean(axis=0)) / vols.std(axis=0)
        cols.append(vols_z)
        model_str += " + " + " + ".join(vol_cols)

    if iq_col == "VIQ_SC":
        suffix += "_viq"
    if vol_cols:
        suffix += "_volcov"

    X = np.column_stack(cols)

    print(f"    {tag} ({mode}, cpt={cpt_short}): n={n}, "
          f"{cog_col} range=[{cog.min():.0f}, {cog.max():.0f}]")

    t_obs, beta, p_param, df_resid, cluster_results, obs_clusters = \
        cluster_permutation_test(Y_k, X, col_of_interest=1,
                                 adj=adj, n_perm=n_perm, rng=rng,
                                 cft_p_values=CFTS)

    lines = [f"Contrast: {tag} ({hemi.upper()}, {group_label}, {mode}, cpt_cov={cpt_short})",
             f"N = {n}",
             f"Model: displacement ~ {model_str}  (all z-scored)",
             f"Permutations: {n_perm}", ""]

    for cft_name, res in cluster_results.items():
        lines.append(f"--- {cft_name} (t threshold = {res['t_threshold']:.3f}, "
                     f"null 95th = {res['null_95th']:.0f}) ---")
        sig_count = sum(1 for c in res["clusters"] if c["significant"])
        sig_verts = sum(c["size"] for c in res["clusters"] if c["significant"])
        lines.append(f"  Significant clusters: {sig_count}, total vertices: {sig_verts}")
        for c in res["clusters"][:15]:
            marker = " *" if c["significant"] else ""
            d = "+" if c["direction"] == "pos" else "-"
            lines.append(f"  cluster {c['cluster_id']:3d} ({d}): "
                         f"size={c['size']:5d}, p={c['p_cluster']:.4f}, "
                         f"peak t={c['peak_t']:.3f}, mean t={c['mean_t']:.3f}{marker}")
        if len(res["clusters"]) > 15:
            lines.append(f"  ... and {len(res['clusters'])-15} smaller clusters")
        lines.append("")

    report = "\n".join(lines)
    print(report)

    out_tag = f"{cog_col}_{group_label.lower()}_{suffix}"
    with open(OUT_DIR / f"cluster_results_{out_tag}_{hemi}.txt", "w") as f:
        f.write(report)

    cluster_label = np.zeros(n_vert, dtype=np.float32)
    sig_mask = np.zeros(n_vert, dtype=bool)
    for c in cluster_results["cft01"]["clusters"]:
        if c["significant"]:
            _sign, cl_verts = obs_clusters["cft01"][c["cluster_id"] - 1]
            cluster_label[cl_verts] = float(c["cluster_id"])
            sig_mask[cl_verts] = True

    pd.DataFrame({
        "vertex": np.arange(1, n_vert + 1),
        "beta": beta, "t_stat": t_obs, "p_param": p_param,
        "cluster_id_cft01": cluster_label.astype(int),
        "sig_cluster_cft01": sig_mask.astype(int),
    }).to_csv(OUT_DIR / f"vertex_stats_{out_tag}_{hemi}.csv", index=False)

    write_vtk_scalars(
        OUT_DIR / f"mean_surface_{hemi}_cog_{out_tag}.vtk",
        *read_vtk_polydata(SHAPE_DIR / f"mean_surface_{hemi}.vtk"),
        [(f"t_{cog_col}", t_obs.astype(np.float32)),
         (f"beta_{cog_col}", beta.astype(np.float32)),
         ("sig_cft01", sig_mask.astype(np.float32)),
         ("cluster_id", cluster_label)])

    return n


# ── Main ──────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--measures", nargs="+", default=DEFAULT_MEASURES)
    ap.add_argument("--cpt-cols", nargs="+", default=DEFAULT_CPT_COLS,
                    help="CPT score columns to test as covariates")
    ap.add_argument("--mode", choices=["subsample", "cptcovar", "both"],
                    default="both")
    ap.add_argument("--group", choices=["22q", "HC"], default="22q")
    ap.add_argument("--iq-col", choices=["FSIQ_SC", "VIQ_SC"], default="FSIQ_SC")
    ap.add_argument("--volume-covariates", action="store_true",
                    help="Add ipsilateral putamen + insula volume as covariates")
    args = ap.parse_args()

    OUT_DIR.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(args.seed)

    clinical = pd.read_csv(REPO / "clinical_metadata.csv")
    load_cols = ["subject", "session", "measure_eTIV", args.iq_col] + \
                args.cpt_cols + args.measures
    cog_raw = pd.read_csv(COG_FP, usecols=load_cols, low_memory=False)
    cog_raw = cog_raw.rename(columns={"subject": "sub", "session": "ses"})

    if args.volume_covariates:
        vol_load_cols = list(VOL_COLS["lh"]) + list(VOL_COLS["rh"])
        vol_df = pd.read_csv(
            Path("/Users/aaronalthauser/MRI_local/myMixedModelsTrajectories/all_fs_volumes.csv"),
            usecols=["subject", "session"] + vol_load_cols, low_memory=False)
        vol_df = vol_df.rename(columns={"subject": "sub", "session": "ses"})
        cog_raw = cog_raw.merge(vol_df, on=["sub", "ses"], how="left")

    modes = ["subsample", "cptcovar"] if args.mode == "both" else [args.mode]

    for hemi in HEMIS:
        print(f"\n{'='*60}\n  {hemi.upper()}\n{'='*60}")

        disp     = np.load(SHAPE_DIR / f"disp_{hemi}.npy")
        sessions = pd.read_csv(SHAPE_DIR / f"sessions_{hemi}.csv")
        n_vert   = disp.shape[1]
        _, faces = read_vtk_polydata(SHAPE_DIR / f"mean_surface_{hemi}.vtk")
        adj      = build_adjacency(faces, n_vert)

        Y_all, first = prepare_data(disp, sessions, clinical, cog_raw)

        mask = first["group"] == args.group
        Y_grp    = Y_all[mask.to_numpy()]
        meta_grp = first[mask].copy()

        vol_cols = VOL_COLS[hemi] if args.volume_covariates else None

        for cpt_col in args.cpt_cols:
            print(f"\n{'─'*60}\n  CPT covariate: {cpt_col}\n{'─'*60}")
            for mode in modes:
                print(f"\n  ── mode: {mode} ──")
                for measure in args.measures:
                    print(f"\n  ── {measure} ──")
                    run_contrast(measure, Y_grp, meta_grp, measure, cpt_col,
                                 adj=adj, n_perm=args.n_perm, rng=rng,
                                 hemi=hemi, n_vert=n_vert, mode=mode,
                                 group_label=args.group,
                                 iq_col=args.iq_col, vol_cols=vol_cols)

    print(f"\n{'='*60}\nDone. Results in {OUT_DIR}/\n{'='*60}")


if __name__ == "__main__":
    main()
