"""
Per-vertex longitudinal test: group x age interaction on signed normal
displacement, using all ~1100 sessions (not just first per subject).

Model (at each vertex):
    disp_{i,j} = b0 + b1*group_i + b2*age_c_{i,j}
                  + b3*(group x age_c)_{i,j} + b4*sex_i
                  + u_i + e_{i,j}
    u_i ~ N(0, sig2_u)   (subject random intercept)
    age_c = age - 15

Primary contrast: b3 (group x age) -- does the 22q claustrum diverge from HC
across age?

Estimation: pooled OLS for the point estimate (BLUE for fixed effects under
random-intercept LMM), Liang-Zeger sandwich SE clustered by subject. Same
beta as MixedLM, valid t under within-subject correlation, fully vectorized
across vertices.

Inference: spatial cluster permutation on the mesh.
  - cluster-forming threshold |t| > 2.0
  - cluster statistic = sum of |t| within connected component (mass)
  - adjacency from mesh faces (edge-connected)
  - subject-level permutation of group labels (keeps trajectories intact)
  - p_cluster = fraction of perms with max_null_mass >= observed_mass

Caveat: permuting `group` nulls both main effect and interaction (composite
null). Standard practice; Freedman-Lane would isolate the interaction.

Outputs to ../../shape_features/lmm/:
  vertex_stats_groupXage_{hemi}.csv     vertex, beta, t, p_param, cluster_id, cluster_p
  cluster_summary_{hemi}.csv            cluster_id, n_vertices, mass, p_cluster
  null_max_cluster_mass_{hemi}.npy      null distribution for diagnostics
  mean_surface_{hemi}_groupXage.vtk     t_stat, cluster_id, sig_cluster scalars

Usage:
  python vertex_tests_lmm.py [--n-perm 5000] [--cft 2.0] [--age-center 15]
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats as sp_stats

REPO      = Path(__file__).resolve().parent.parent.parent
SHAPE_DIR = REPO / "shape_features"
OUT_DIR   = SHAPE_DIR / "lmm"
HEMIS     = ["lh", "rh"]


# ──────────────────────────────────────────────────────────────────────────
# VTK I/O (kept consistent with existing scripts in this folder)
# ──────────────────────────────────────────────────────────────────────────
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
        fh.write("# vtk DataFile Version 2.0\nclaustrum lmm\nASCII\n")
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


# ──────────────────────────────────────────────────────────────────────────
# Mesh adjacency + connected components
# ──────────────────────────────────────────────────────────────────────────
def build_adjacency(faces, n_vert):
    """Return list-of-arrays: adj[v] = neighbors of vertex v (edge-connected)."""
    nbrs = [set() for _ in range(n_vert)]
    for a, b, c in faces:
        nbrs[a].add(b); nbrs[a].add(c)
        nbrs[b].add(a); nbrs[b].add(c)
        nbrs[c].add(a); nbrs[c].add(b)
    return [np.array(sorted(s), dtype=np.int32) for s in nbrs]


def cluster_label(active, adj):
    """BFS connected components on `active` (bool mask). Returns int label per
    vertex; 0 = inactive, 1..K = cluster id."""
    n = len(active)
    lab = np.zeros(n, dtype=np.int32)
    cid = 0
    for seed in np.where(active)[0]:
        if lab[seed]:
            continue
        cid += 1
        stack = [seed]
        while stack:
            v = stack.pop()
            if lab[v]:
                continue
            lab[v] = cid
            for w in adj[v]:
                if active[w] and not lab[w]:
                    stack.append(w)
    return lab, cid


def cluster_masses(t_abs, active, adj):
    """Return (labels, masses) where masses[k] = sum |t| over cluster k."""
    lab, K = cluster_label(active, adj)
    if K == 0:
        return lab, np.zeros(0)
    masses = np.zeros(K)
    for k in range(1, K + 1):
        masses[k - 1] = t_abs[lab == k].sum()
    return lab, masses


# ──────────────────────────────────────────────────────────────────────────
# Vectorized OLS with subject-clustered sandwich SE
# ──────────────────────────────────────────────────────────────────────────
def fit_sandwich(X, Y, subj_idx_list, contrast_col):
    """OLS fit + Liang-Zeger sandwich SE, vectorized across V vertices.
    Returns (beta_contrast, t_contrast, df_resid)."""
    n, k = X.shape
    V = Y.shape[1]
    G = len(subj_idx_list)

    XtX_inv = np.linalg.inv(X.T @ X)        # (k, k)
    beta = XtX_inv @ (X.T @ Y)              # (k, V)
    resid = Y - X @ beta                    # (n, V)

    meat = np.zeros((V, k, k))
    for idx in subj_idx_list:
        Xg = X[idx]                         # (n_g, k)
        rg = resid[idx]                     # (n_g, V)
        s = Xg.T @ rg                       # (k, V)
        meat += np.einsum('kv,lv->vkl', s, s)

    correction = (G / (G - 1.0)) * ((n - 1.0) / (n - k))
    vcov = np.einsum('ij,vjk,kl->vil', XtX_inv, meat, XtX_inv) * correction
    se = np.sqrt(vcov[:, contrast_col, contrast_col])
    b  = beta[contrast_col, :]
    t  = b / se
    return b, t, n - k


# ──────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm",     type=int,   default=5000)
    ap.add_argument("--cft",        type=float, default=2.0)
    ap.add_argument("--age-center", type=float, default=15.0)
    ap.add_argument("--seed",       type=int,   default=42)
    args = ap.parse_args()

    OUT_DIR.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(args.seed)
    clinical = pd.read_csv(REPO / "clinical_metadata_full.csv")

    for hemi in HEMIS:
        print(f"\n{'='*60}\n  {hemi.upper()}\n{'='*60}")

        disp = np.load(SHAPE_DIR / f"disp_{hemi}.npy").astype(np.float64)
        sessions = pd.read_csv(SHAPE_DIR / f"sessions_{hemi}.csv")
        v_mesh, faces = read_vtk_polydata(SHAPE_DIR / f"mean_surface_{hemi}.vtk")
        n_vert = disp.shape[1]

        merged = sessions.reset_index().merge(clinical, on=["sub", "ses"])
        n_before = len(merged)
        merged = merged.dropna(subset=["age", "sex", "group"])
        merged = merged.sort_values("index").reset_index(drop=True)
        if len(merged) < n_before:
            print(f"  dropped {n_before - len(merged)} sessions with missing "
                  f"age/sex/group covariate(s)")
        row_idx = merged["index"].to_numpy()
        Y = disp[row_idx]                                       # (n, V)
        n = Y.shape[0]

        age_c = merged["age"].to_numpy() - args.age_center
        sex   = pd.Categorical(merged["sex"]).codes.astype(float)
        group_sess = (merged["group"] == "22q").astype(float).to_numpy()

        # design: [1, group, age_c, group*age_c, sex]
        def build_X(grp):
            return np.column_stack([np.ones(n), grp, age_c, grp * age_c, sex])

        # subject -> row indices within `merged`
        sub_ids = merged["sub"].to_numpy()
        subj_idx_list = [np.where(sub_ids == s)[0]
                         for s in pd.unique(sub_ids)]
        # subject-level group (time-invariant)
        sub_group = np.array([group_sess[idx[0]] for idx in subj_idx_list])
        G_subj = len(subj_idx_list)
        n_22q = int(sub_group.sum())
        print(f"  sessions: {n}  subjects: {G_subj}  ({n_22q} 22q)  "
              f"vertices: {n_vert}")

        adj = build_adjacency(faces, n_vert)

        # ── Observed ──
        X = build_X(group_sess)
        beta_obs, t_obs, df_resid = fit_sandwich(X, Y, subj_idx_list, contrast_col=3)
        p_param = 2 * sp_stats.norm.sf(np.abs(t_obs))    # large-n => z

        active = np.abs(t_obs) > args.cft
        lab_obs, mass_obs = cluster_masses(np.abs(t_obs), active, adj)
        print(f"  observed: {len(mass_obs)} clusters above |t|>{args.cft}"
              + (f", max mass={mass_obs.max():.1f}" if len(mass_obs) else ""))

        # ── Permutation ──
        max_null = np.empty(args.n_perm)
        for i in range(args.n_perm):
            perm = rng.permutation(sub_group)
            grp_sess_perm = np.empty(n)
            for g_perm, idx in zip(perm, subj_idx_list):
                grp_sess_perm[idx] = g_perm
            X_p = build_X(grp_sess_perm)
            _, t_p, _ = fit_sandwich(X_p, Y, subj_idx_list, contrast_col=3)
            active_p = np.abs(t_p) > args.cft
            _, masses_p = cluster_masses(np.abs(t_p), active_p, adj)
            max_null[i] = masses_p.max() if len(masses_p) else 0.0
            if (i + 1) % 500 == 0:
                print(f"    perm {i+1}/{args.n_perm}", flush=True)

        # ── Cluster p-values ──
        p_clusters = np.array([(max_null >= m).sum() / args.n_perm
                               for m in mass_obs])
        vertex_cluster_p = np.full(n_vert, np.nan)
        for k, pc in enumerate(p_clusters, start=1):
            vertex_cluster_p[lab_obs == k] = pc

        # ── Write ──
        pd.DataFrame({
            "vertex":     np.arange(1, n_vert + 1),
            "beta":       beta_obs,
            "t_stat":     t_obs,
            "p_param":    p_param,
            "cluster_id": lab_obs,
            "cluster_p":  vertex_cluster_p,
        }).to_csv(OUT_DIR / f"vertex_stats_groupXage_{hemi}.csv", index=False)

        pd.DataFrame({
            "cluster_id":  np.arange(1, len(mass_obs) + 1),
            "n_vertices":  [(lab_obs == k).sum() for k in range(1, len(mass_obs) + 1)],
            "mass":        mass_obs,
            "p_cluster":   p_clusters,
        }).to_csv(OUT_DIR / f"cluster_summary_{hemi}.csv", index=False)

        np.save(OUT_DIR / f"null_max_cluster_mass_{hemi}.npy", max_null)

        sig_cluster = (vertex_cluster_p < 0.05).astype(np.float32)
        write_vtk_scalars(
            OUT_DIR / f"mean_surface_{hemi}_groupXage.vtk",
            v_mesh, faces,
            [("t_stat",      t_obs.astype(np.float32)),
             ("cluster_id",  lab_obs.astype(np.float32)),
             ("sig_cluster", sig_cluster)])

        n_sig_clu = int((p_clusters < 0.05).sum())
        print(f"  significant clusters (p<0.05): {n_sig_clu}")
        for k, (m, p) in enumerate(zip(mass_obs, p_clusters), 1):
            mark = " *" if p < 0.05 else ""
            print(f"    cluster {k}: n={(lab_obs==k).sum()}, "
                  f"mass={m:.1f}, p={p:.4f}{mark}")

    print(f"\nDone. Results in {OUT_DIR}/")


if __name__ == "__main__":
    main()
