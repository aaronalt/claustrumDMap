"""
build_subject_templates.py

Construct unbiased within-subject claustrum mesh templates via robust
Generalized Procrustes Analysis (GPA) with Tukey-biweight per-vertex
weights. Surface analogue of FreeSurfer's mri_robust_template
(Reuter et al., NeuroImage 2012, doi:10.1016/j.neuroimage.2012.02.084).

  mri_robust_template (volume)            | this script (surface mesh)
  ----------------------------------------|----------------------------------
  iterative unbiased mean of N T1s        | iterative unbiased mean of N meshes
  per-VOXEL Tukey-biweight weights        | per-VERTEX Tukey-biweight weights
  rigid registration via Gauss-Newton on  | rigid registration via closed-form
    intensity residuals                   |   SVD on vertex residuals
  halfway-space init avoids resampling    | vertex-wise mean init avoids
    asymmetry                             |   privileging any visit; no resampling
                                          |   needed because we have explicit
                                          |   vertex correspondence
  converges when template update < eps    | converges when max vertex shift < eps

References for the Methods section:
  Gower, J.C. (1975) "Generalized Procrustes Analysis." Psychometrika 40:33-51.
  Dryden, I.L. & Mardia, K.V. (2016) Statistical Shape Analysis, 2nd ed., ch. 5.
  Reuter, M., Rosas, H.D., Fischl, B. (2010) "Highly accurate inverse consistent
    registration: a robust approach." NeuroImage 53:1181-1196.
  Reuter, M., Schmansky, N.J., Rosas, H.D., Fischl, B. (2012) "Within-Subject
    Template Estimation for Unbiased Longitudinal Image Analysis." NeuroImage
    61:1402-1418.

Outputs to shape_features/subject_templates/:
  <sub>_{hemi}_template.vtk             unbiased within-subject mean shape
  subject_templates_{hemi}.npy          (n_sub, n_vert, 3) stacked
  grand_template_{hemi}.vtk             mean of subject templates (group-balanced)
  per_session_transforms_{hemi}.csv     R (9 floats), t (3 floats) per session
  subjects_{hemi}.csv                   n_visits, n_iter, final_delta,
                                          mean_residual, mean_kept_frac

Usage:
  python build_subject_templates.py
  python build_subject_templates.py --metadata ../clinical_metadata.csv --verbose
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from lapy import TriaMesh

REPO = Path(__file__).resolve().parent.parent.parent
REG_DIR = REPO / "spharm_input_registered"
OUT_DIR = REPO / "shape_features" / "subject_templates"
EULER_CSV = Path("/Users/aaronalthauser/MRI_local/all_fs_volumes_backup.csv")
EXCLUDED_SUBJECTS_CSV = REPO / "shape_features" / "excluded_subjects.csv"
EULER_THRESHOLD = -1.5
HEMIS = ["lh", "rh"]


def load_excluded_subjects():
    """Subject-level exclusions documented for the paper. See
    shape_features/excluded_subjects.csv for reasons and evidence."""
    if not EXCLUDED_SUBJECTS_CSV.exists():
        return set()
    df = pd.read_csv(EXCLUDED_SUBJECTS_CSV)
    excluded = set(df["sub"].astype(str))
    print(f"  Subject exclusions: {len(excluded)} subjects from "
          f"{EXCLUDED_SUBJECTS_CSV.name}")
    return excluded


# -----------------------------------------------------------------------------
# 1. WEIGHTED RIGID PROCRUSTES  ==  mri_robust_register's rigid step
# -----------------------------------------------------------------------------
def weighted_rigid_procrustes(V, T, w):
    """
    Closed-form rotation R and translation t minimising
        Sum_v  w(v) * || R V(v) + t  -  T(v) ||^2

    FreeSurfer (mri_robust_register, Reuter et al. 2010) solves the same
    weighted least-squares problem via Gauss-Newton on intensity residuals
    because it must find correspondences and the transform jointly. We get
    a closed form because the registration step in register_meshes_remesh.py
    already established explicit vertex correspondence (every visit shares
    the template triangulation).

    Math (Umeyama 1991; Sorkine "Least-Squares Rigid Motion Using SVD" 2017):
      1. weighted centroids c_V, c_T
      2. centre both clouds:  Vc = V - c_V,  Tc = T - c_T
      3. weighted cross-covariance H = sum_v w(v) Vc(v) Tc(v)^T   (3x3)
      4. SVD: H = U S V_svd^T
      5. R = V_svd * diag(1, 1, sign(det(V_svd U^T))) * U^T
         (the sign term is the reflection guard - without it the optimum
          could be an improper rotation when residuals are degenerate or
          weights are very sparse)
      6. t = c_T - R c_V
    """
    w = w / (w.sum() + 1e-12)
    c_V = (w[:, None] * V).sum(axis=0)
    c_T = (w[:, None] * T).sum(axis=0)
    Vc, Tc = V - c_V, T - c_T
    H = (w[:, None] * Vc).T @ Tc
    U, _, Vt = np.linalg.svd(H)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ D @ U.T
    t = c_T - R @ c_V
    return R, t


# -----------------------------------------------------------------------------
# 2. TUKEY BIWEIGHT  ==  the M-estimator inside mri_robust_register
# -----------------------------------------------------------------------------
def tukey_weights(residuals, c_tune=4.685):
    """
    Per-vertex weight function used to down-weight outlier residuals.

        w(r) = (1 - (r / (c*sigma))^2)^2     for |r| < c*sigma
               0                              otherwise

    where sigma = MAD(r) / 0.6745 is a robust scale estimate. The 0.6745
    constant makes MAD a consistent estimator of sigma for Gaussian
    residuals. c_tune = 4.685 gives 95% asymptotic efficiency under
    Gaussian noise (Holland & Welsch 1977) - and is the same default
    mri_robust_register uses (Reuter et al. 2010 sec 2.3).

    Effect: vertices whose residual exceeds ~4.7 sigma contribute 0 to
    both the rigid fit AND the template update. This neutralises:
      - segmentation noise on a single visit
      - registration jitter at irregular boundary regions
      - rare local deformations (cyst, atrophy spike) that should not
        pull the template
    """
    r = np.asarray(residuals)
    mad = np.median(np.abs(r - np.median(r)))
    sigma = mad / 0.6745 if mad > 1e-9 else r.std() + 1e-9
    u = r / (c_tune * sigma)
    return np.where(np.abs(u) < 1.0, (1 - u**2) ** 2, 0.0)


# -----------------------------------------------------------------------------
# 3. WITHIN-SUBJECT ROBUST GPA  ==  outer loop of mri_robust_template
# -----------------------------------------------------------------------------
def build_subject_template(V_subj, max_iter=20, tol_mm=1e-3,
                           c_tune=4.685, verbose=False):
    """
    V_subj : (K, N, 3) - K visits of one subject, shared triangulation.

    Returns T (N,3), Rs (K,3,3), ts (K,3), info dict.

    Loop structure mirrors mri_robust/Registration.cpp main iteration:

      INIT     : T = vertex-wise mean of V_subj.
                 FreeSurfer uses halfway-space init (Reuter 2010 sec 2.4)
                 to avoid resampling asymmetry between A->B and B->A. We
                 don't resample - we have correspondence - so the plain
                 mean is already unbiased w.r.t. each visit.

      REPEAT until max vertex shift < tol_mm OR max_iter:
        for each visit k:
          (a) residuals  r0 = || aligned_k(v) - T(v) ||   (per vertex)
          (b) Tukey weights w0 from r0
          (c) weighted Procrustes (R_k, t_k) of ORIGINAL V_k -> T using w0
              -- mirrors mri_robust_register's robust rigid step
          (d) apply (R_k, t_k) to V_k to get aligned_k
          (e) recompute residuals r1 and weights w1 on aligned_k
              -- equivalent to FreeSurfer's reweight-after-update pass

        update template:
          T(v) = sum_k w1_k(v) * aligned_k(v)  /  sum_k w1_k(v)
        ==  mri_robust_template's robust weighted intensity average,
            done in 3-D coordinate space instead of voxel-intensity space.
    """
    K, N, _ = V_subj.shape
    T = V_subj.mean(axis=0)
    Rs = np.tile(np.eye(3), (K, 1, 1))
    ts = np.zeros((K, 3))
    aligned = V_subj.copy()

    delta = 0.0
    it = 0
    weights = np.ones((K, N))
    for it in range(max_iter):
        weights = np.empty((K, N))
        for k in range(K):
            r0 = np.linalg.norm(aligned[k] - T, axis=1)
            w0 = tukey_weights(r0, c_tune)
            R, t = weighted_rigid_procrustes(V_subj[k], T, w0)
            Rs[k], ts[k] = R, t
            aligned[k] = V_subj[k] @ R.T + t
            r1 = np.linalg.norm(aligned[k] - T, axis=1)
            weights[k] = tukey_weights(r1, c_tune)

        W = weights.sum(axis=0) + 1e-12
        T_new = (weights[:, :, None] * aligned).sum(axis=0) / W[:, None]
        delta = np.linalg.norm(T_new - T, axis=1).max()
        T = T_new
        if verbose:
            print(f"    iter {it+1:02d}  delta_max={delta:.4f} mm  "
                  f"mean_w={weights.mean():.3f}  kept={(weights>0).mean():.3f}")
        if delta < tol_mm:
            break

    mean_resid = float(np.mean([np.linalg.norm(aligned[k] - T, axis=1).mean()
                                for k in range(K)]))
    info = dict(n_iter=it + 1, final_delta_mm=float(delta),
                mean_residual_mm=mean_resid,
                mean_kept_frac=float((weights > 0).mean()))
    return T, Rs, ts, info


# -----------------------------------------------------------------------------
# I/O helpers
# -----------------------------------------------------------------------------
def write_vtk(path, v, f):
    with open(path, "w") as fh:
        fh.write("# vtk DataFile Version 2.0\nsubject template\nASCII\n")
        fh.write("DATASET POLYDATA\n")
        fh.write(f"POINTS {v.shape[0]} float\n")
        for p in v:
            fh.write(f"{p[0]} {p[1]} {p[2]}\n")
        fh.write(f"POLYGONS {f.shape[0]} {f.shape[0]*4}\n")
        for tri in f:
            fh.write(f"3 {tri[0]} {tri[1]} {tri[2]}\n")


def parse_session(path, hemi):
    stem = path.stem.replace(f"_{hemi}_claustrum", "")
    parts = stem.split("_")
    return {"sub": parts[0], "ses": parts[1], "file": path.name}


def load_euler_qc():
    if not EULER_CSV.exists():
        print(f"  WARNING: {EULER_CSV} not found, skipping QC filter")
        return set()
    df = pd.read_csv(EULER_CSV, usecols=["subject", "session", "euler_z"])
    bad = df[df["euler_z"] < EULER_THRESHOLD]
    print(f"  Euler QC: excluding {len(bad)} of {len(df)} sessions")
    return set(zip(bad["subject"], bad["session"]))


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", default=None,
                    help="CSV with sub,ses,group columns. If given, the grand "
                         "template is balanced as the mean of group means.")
    ap.add_argument("--max-iter", type=int, default=20)
    ap.add_argument("--tol-mm", type=float, default=1e-3)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    exclude = load_euler_qc()
    excluded_subs = load_excluded_subjects()
    meta = pd.read_csv(args.metadata) if args.metadata else None

    for hemi in HEMIS:
        files = sorted(REG_DIR.glob(f"*_{hemi}_claustrum.vtk"))
        if not files:
            print(f"  no files matching *_{hemi}_claustrum.vtk, skipping\n")
            continue
        df = pd.DataFrame([parse_session(p, hemi) for p in files])
        df["path"] = [str(p) for p in files]
        df = df[~df.apply(lambda r: (r["sub"], r["ses"]) in exclude, axis=1)]
        n_before = df["sub"].nunique()
        df = df[~df["sub"].isin(excluded_subs)]
        n_after = df["sub"].nunique()
        if excluded_subs:
            print(f"  Removed {n_before - n_after} subjects from documented "
                  f"exclusion list")
        print(f"=== {hemi.upper()} ===  {len(df)} sessions, "
              f"{df['sub'].nunique()} subjects")

        faces = TriaMesh.read_vtk(df["path"].iloc[0]).t

        subj_rows, xform_rows, subj_templates, subj_ids = [], [], [], []

        for sub, grp in df.groupby("sub"):
            V_subj = np.stack([TriaMesh.read_vtk(p).v for p in grp["path"]],
                              axis=0)

            if V_subj.shape[0] == 1:
                T, Rs, ts = V_subj[0], np.eye(3)[None], np.zeros((1, 3))
                info = dict(n_iter=0, final_delta_mm=0.0,
                            mean_residual_mm=0.0, mean_kept_frac=1.0)
            else:
                T, Rs, ts, info = build_subject_template(
                    V_subj, max_iter=args.max_iter, tol_mm=args.tol_mm,
                    verbose=args.verbose)

            write_vtk(OUT_DIR / f"{sub}_{hemi}_template.vtk", T, faces)
            subj_templates.append(T)
            subj_ids.append(sub)
            subj_rows.append(dict(sub=sub, n_visits=V_subj.shape[0],
                                  **info, hemi=hemi))
            for (_, row), R, t in zip(grp.iterrows(), Rs, ts):
                xform_rows.append(dict(
                    sub=row["sub"], ses=row["ses"], hemi=hemi,
                    **{f"R{i}{j}": R[i, j] for i in range(3) for j in range(3)},
                    tx=t[0], ty=t[1], tz=t[2]))

        pd.DataFrame(subj_rows).to_csv(
            OUT_DIR / f"subjects_{hemi}.csv", index=False)
        pd.DataFrame(xform_rows).to_csv(
            OUT_DIR / f"per_session_transforms_{hemi}.csv", index=False)
        subj_templates = np.stack(subj_templates, axis=0)
        np.save(OUT_DIR / f"subject_templates_{hemi}.npy", subj_templates)

        # Grand template - unbiased w.r.t. visit count by construction;
        # also unbiased w.r.t. group imbalance if metadata is supplied.
        if meta is not None and "group" in meta.columns:
            sub_grp = (meta.drop_duplicates("sub")
                           .set_index("sub")["group"].to_dict())
            groups = np.array([sub_grp.get(s) for s in subj_ids])
            unique_g = sorted({g for g in groups if g is not None})
            per_g = np.stack([subj_templates[groups == g].mean(axis=0)
                              for g in unique_g])
            grand = per_g.mean(axis=0)
            print(f"  grand template balanced across groups: {unique_g}")
        else:
            grand = subj_templates.mean(axis=0)

        write_vtk(OUT_DIR / f"grand_template_{hemi}.vtk", grand, faces)
        print(f"  wrote {len(subj_templates)} subject templates "
              f"+ grand template\n")

    print("Done.")


if __name__ == "__main__":
    main()
