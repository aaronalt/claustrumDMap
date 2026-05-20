"""
Csernansky-style per-vertex shape features on registered claustrum meshes.

Mirrors the method in:
  Csernansky et al. (2005) "Preclinical detection of Alzheimer's disease:
  hippocampal shape and volume predict dementia onset in the elderly."
  NeuroImage 25:783-792.

Pipeline:
  1. Load all subjects from spharm_input_registered/ (shared template
     triangulation, produced by register_meshes_remesh.py).
  2. Build a group-mean surface per hemisphere.
  3. Per-vertex signed normal displacement from the mean surface (mm).
     Negative = inward, positive = outward, exactly matching Csernansky.
  4. Per-vertex log area ratio (log-Jacobian analog) from LaPy's lumped
     mass matrix. Signed expansion/contraction field.

Outputs (../shape_features/ relative to repo root):
  mean_surface_{hemi}.vtk   - group mean mesh
  disp_{hemi}.npy           - (n_subj, n_vert) signed normal disp (mm)
  logjac_{hemi}.npy         - (n_subj, n_vert) log per-vertex area ratio
  sessions_{hemi}.csv       - row order (sub, ses, file)

Reference template options:
  --mean-mode pooled         (default) plain arithmetic mean across all subjects
  --mean-mode balanced       average of HC mean and 22q mean (requires metadata)
                             use this if HC:22q is imbalanced by more than ~2:1

Usage:
  python compute_displacement_jacobian.py
  python compute_displacement_jacobian.py --mean-mode balanced \
         --metadata ../clinical_metadata.csv
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from lapy import TriaMesh, Solver

REPO = Path(__file__).resolve().parent.parent.parent
REG_DIR = REPO / "spharm_input_registered"
OUT_DIR = REPO / "shape_features"
SUBJ_TPL_DIR = OUT_DIR / "subject_templates"
EXCLUDED_SUBJECTS_CSV = OUT_DIR / "excluded_subjects.csv"
EULER_CSV = Path("/Users/aaronalthauser/MRI_local/all_fs_volumes_backup.csv")
EULER_THRESHOLD = -1.5  # exclude sessions with euler_z below this
HEMIS = ["lh", "rh"]


def load_excluded_subjects():
    """Subject-level exclusions documented in shape_features/excluded_subjects.csv."""
    if not EXCLUDED_SUBJECTS_CSV.exists():
        return set()
    df = pd.read_csv(EXCLUDED_SUBJECTS_CSV)
    excluded = set(df["sub"].astype(str))
    print(f"  Subject exclusions: {len(excluded)} subjects from "
          f"{EXCLUDED_SUBJECTS_CSV.name}")
    return excluded


def read_vtk_polydata(path):
    """Read ASCII VTK polydata written by build_subject_templates.py / this script."""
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


def vertex_lumped_area(mesh):
    """Per-vertex 'area' = diagonal of the lumped FEM mass matrix.
    Equals (1/3) * sum of incident triangle areas. This is the standard
    discrete analog of the Jacobian determinant on a triangle mesh.
    """
    solver = Solver(mesh, lump=True)
    return np.asarray(solver.mass.diagonal()).ravel()


def vertex_normals_from_faces(v, f):
    """Angle-weighted vertex normals. Robust to irregular triangulations."""
    tri = v[f]
    e0 = tri[:, 1] - tri[:, 0]
    e1 = tri[:, 2] - tri[:, 1]
    e2 = tri[:, 0] - tri[:, 2]
    fn = np.cross(e0, -e2)
    fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12

    def corner_angle(a, b):
        a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
        b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
        return np.arccos(np.clip((a * b).sum(1), -1, 1))

    ang = np.stack([
        corner_angle(e0, -e2),
        corner_angle(-e0, e1),
        corner_angle(-e1, e2),
    ], axis=1)  # (n_tri, 3)

    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, f[:, k], ang[:, k, None] * fn)
    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
    return vn


def write_vtk(path, v, f):
    with open(path, "w") as fh:
        fh.write("# vtk DataFile Version 2.0\n")
        fh.write("group mean surface\n")
        fh.write("ASCII\n")
        fh.write("DATASET POLYDATA\n")
        fh.write(f"POINTS {v.shape[0]} float\n")
        for p in v:
            fh.write(f"{p[0]} {p[1]} {p[2]}\n")
        fh.write(f"POLYGONS {f.shape[0]} {f.shape[0] * 4}\n")
        for t in f:
            fh.write(f"3 {t[0]} {t[1]} {t[2]}\n")


def parse_session(path, hemi):
    stem = path.stem.replace(f"_{hemi}_claustrum", "")
    parts = stem.split("_")
    return {"sub": parts[0], "ses": parts[1], "file": path.name}


def load_euler_qc():
    """Load euler z-scores and return set of (subject, session) to exclude."""
    if not EULER_CSV.exists():
        print(f"  WARNING: {EULER_CSV} not found, skipping QC filter")
        return set()
    df = pd.read_csv(EULER_CSV, usecols=["subject", "session", "euler_z"])
    bad = df[df["euler_z"] < EULER_THRESHOLD]
    excluded = set(zip(bad["subject"], bad["session"]))
    print(f"  Euler QC: {len(excluded)} sessions with euler_z < {EULER_THRESHOLD} "
          f"(of {len(df)} total)")
    return excluded


def load_hemisphere(hemi, exclude_sessions=None, exclude_subjects=None):
    files = sorted(REG_DIR.glob(f"*_{hemi}_claustrum.vtk"))
    if not files:
        return None

    # Filter out sessions failing Euler QC
    if exclude_sessions:
        kept_files = []
        for p in files:
            info = parse_session(p, hemi)
            if (info["sub"], info["ses"]) not in exclude_sessions:
                kept_files.append(p)
            else:
                print(f"    excluded {info['sub']} {info['ses']} (euler QC)")
        files = kept_files

    # Filter out subjects in documented exclusion list
    if exclude_subjects:
        before = len(files)
        files = [p for p in files
                 if parse_session(p, hemi)["sub"] not in exclude_subjects]
        if before != len(files):
            print(f"    excluded {before - len(files)} sessions "
                  f"from {len(exclude_subjects)} listed subjects")

    meshes = [TriaMesh.read_vtk(str(p)) for p in files]
    faces = meshes[0].t
    for m in meshes[1:]:
        if m.t.shape != faces.shape or not np.array_equal(m.t, faces):
            raise RuntimeError(
                "face mismatch across subjects — rerun register_meshes_remesh.py "
                "so every subject shares the template triangulation"
            )
    V = np.stack([m.v for m in meshes], axis=0)  # (S, N, 3)
    sessions = pd.DataFrame([parse_session(p, hemi) for p in files])
    return V, faces, sessions


def compute_mean_v(V, sessions, mode, metadata_path):
    if mode == "pooled":
        return V.mean(axis=0)

    if mode == "balanced":
        if metadata_path is None:
            raise ValueError("--mean-mode balanced requires --metadata")
        meta = pd.read_csv(metadata_path)
        merged = sessions.merge(meta[["sub", "ses", "group"]],
                                on=["sub", "ses"], how="left")
        has_group = merged["group"].notna()
        if not has_group.all():
            n_miss = (~has_group).sum()
            print(f"    WARNING: {n_miss} sessions missing group in metadata, "
                  f"using {has_group.sum()} for balanced mean")
            merged = merged[has_group].reset_index(drop=True)
            V = V[has_group.values]
        groups = merged["group"].unique()
        if len(groups) < 2:
            raise ValueError(f"balanced mean needs >=2 groups, got {groups}")
        per_group = []
        for g in sorted(groups):
            mask = (merged["group"] == g).values
            per_group.append(V[mask].mean(axis=0))
            print(f"    group {g}: {mask.sum()} subjects")
        return np.mean(np.stack(per_group, axis=0), axis=0)

    raise ValueError(f"unknown mean mode: {mode}")


def run_longitudinal(hemi, exclude_sessions, exclude_subjects):
    """Longitudinal mode.

    Reference shape = grand_template_{hemi}.vtk built by
    build_subject_templates.py (unbiased two-stage GPA: per-subject
    robust template, then mean across subject templates, optionally
    group-balanced). Every session is brought into that common frame
    via the rigid transform saved during template construction, then
    signed normal displacement is measured vs the grand template.

    Two displacement fields are emitted:
      disp_{hemi}.npy        session vs GRAND template
                              -- cross-sectional / group-level signal
      disp_within_{hemi}.npy session vs that subject's own template
                              -- pure within-subject change, baseline
                                 anatomy removed (use for trajectory /
                                 group x age models that should not be
                                 confounded by between-subject shape)

    Both arrays share the same row order (sessions_{hemi}.csv).
    """
    grand_path  = SUBJ_TPL_DIR / f"grand_template_{hemi}.vtk"
    subj_tpl_npy = SUBJ_TPL_DIR / f"subject_templates_{hemi}.npy"
    xform_csv    = SUBJ_TPL_DIR / f"per_session_transforms_{hemi}.csv"
    subjects_csv = SUBJ_TPL_DIR / f"subjects_{hemi}.csv"
    for p in (grand_path, subj_tpl_npy, xform_csv, subjects_csv):
        if not p.exists():
            raise FileNotFoundError(
                f"longitudinal mode needs {p} -- run build_subject_templates.py first")

    grand_v, faces = read_vtk_polydata(str(grand_path))
    subj_templates = np.load(subj_tpl_npy)        # (n_sub, N, 3)
    xforms = pd.read_csv(xform_csv)               # one row per session
    subj_ids = pd.read_csv(subjects_csv)["sub"].tolist()
    sub_to_idx = {s: i for i, s in enumerate(subj_ids)}

    # Honor session and subject exclusion lists for the displacement output too
    if exclude_sessions:
        xforms = xforms[~xforms.apply(
            lambda r: (r["sub"], r["ses"]) in exclude_sessions, axis=1)]
    if exclude_subjects:
        xforms = xforms[~xforms["sub"].isin(exclude_subjects)]
    xforms = xforms.reset_index(drop=True)

    files = sorted(REG_DIR.glob(f"*_{hemi}_claustrum.vtk"))
    file_index = {(parse_session(p, hemi)["sub"],
                   parse_session(p, hemi)["ses"]): p for p in files}

    N = grand_v.shape[0]
    S = len(xforms)
    print(f"  sessions to process: {S}  vertices: {N}  faces: {faces.shape[0]}")

    # Vectorize: load each session, apply its rigid transform, then measure disp
    aligned = np.empty((S, N, 3), dtype=np.float64)
    miss = []
    for i, row in xforms.iterrows():
        key = (row["sub"], row["ses"])
        if key not in file_index:
            miss.append(key); continue
        V_k = TriaMesh.read_vtk(str(file_index[key])).v
        R = np.array([[row[f"R{a}{b}"] for b in range(3)] for a in range(3)])
        t = np.array([row["tx"], row["ty"], row["tz"]])
        aligned[i] = V_k @ R.T + t
    if miss:
        print(f"    WARNING: {len(miss)} sessions in transforms CSV have no mesh on disk")

    # Cross-sectional displacement: aligned visit vs GRAND template
    normals_grand = vertex_normals_from_faces(grand_v, faces)
    disp_cross = np.einsum("svd,vd->sv", aligned - grand_v[None], normals_grand)

    # Within-subject displacement: aligned visit vs that subject's own template
    disp_within = np.empty((S, N), dtype=np.float64)
    for i, row in xforms.iterrows():
        sub_idx = sub_to_idx.get(row["sub"])
        if sub_idx is None:
            disp_within[i] = np.nan; continue
        T_sub = subj_templates[sub_idx]
        n_sub = vertex_normals_from_faces(T_sub, faces)
        disp_within[i] = np.einsum("vd,vd->v", aligned[i] - T_sub, n_sub)

    # Log per-vertex area ratio vs grand template (cross-sectional Jacobian)
    grand_mesh = TriaMesh(grand_v, faces)
    a_grand = vertex_lumped_area(grand_mesh)
    log_jac = np.empty((S, N), dtype=np.float64)
    for i in range(S):
        a_s = vertex_lumped_area(TriaMesh(aligned[i], faces))
        log_jac[i] = np.log(a_s / a_grand)

    # Persist outputs alongside the previous mode's outputs
    write_vtk(str(OUT_DIR / f"mean_surface_{hemi}.vtk"), grand_v, faces)
    np.save(OUT_DIR / f"disp_{hemi}.npy", disp_cross.astype(np.float32))
    np.save(OUT_DIR / f"disp_within_{hemi}.npy", disp_within.astype(np.float32))
    np.save(OUT_DIR / f"logjac_{hemi}.npy", log_jac.astype(np.float32))
    sessions_out = xforms[["sub", "ses"]].copy()
    sessions_out["file"] = sessions_out.apply(
        lambda r: f"{r['sub']}_{r['ses']}_{hemi}_claustrum.vtk", axis=1)
    sessions_out.to_csv(OUT_DIR / f"sessions_{hemi}.csv", index=False)

    print(f"  disp (vs grand) : mean |{np.abs(disp_cross).mean():.3f}| mm, "
          f"range [{disp_cross.min():.2f}, {disp_cross.max():.2f}]")
    print(f"  disp (within)   : mean |{np.abs(disp_within).mean():.3f}| mm, "
          f"range [{np.nanmin(disp_within):.2f}, {np.nanmax(disp_within):.2f}]")
    print(f"  log-jac         : SD {log_jac.std():.3f}, "
          f"range [{log_jac.min():.2f}, {log_jac.max():.2f}]")
    print(f"  wrote disp_{hemi}.npy, disp_within_{hemi}.npy, logjac_{hemi}.npy, "
          f"mean_surface_{hemi}.vtk, sessions_{hemi}.csv\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mean-mode",
                    choices=["pooled", "balanced", "longitudinal"],
                    default="longitudinal")
    ap.add_argument("--metadata", type=str, default=None,
                    help="CSV with columns sub,ses,group (required for balanced)")
    args = ap.parse_args()

    OUT_DIR.mkdir(exist_ok=True)
    print(f"Registered meshes: {REG_DIR}")
    print(f"Output:            {OUT_DIR}")
    print(f"Mean mode:         {args.mean_mode}\n")

    exclude = load_euler_qc()
    excluded_subs = load_excluded_subjects()

    for hemi in HEMIS:
        print(f"=== {hemi.upper()} ===")
        if args.mean_mode == "longitudinal":
            run_longitudinal(hemi, exclude, excluded_subs)
            continue

        loaded = load_hemisphere(hemi, exclude_sessions=exclude,
                                 exclude_subjects=excluded_subs)
        if loaded is None:
            print(f"  no files matching *_{hemi}_claustrum.vtk, skipping\n")
            continue
        V, faces, sessions = loaded
        S, N, _ = V.shape
        print(f"  subjects: {S}  vertices: {N}  faces: {faces.shape[0]}")

        mean_v = compute_mean_v(V, sessions, args.mean_mode, args.metadata)
        mean_mesh = TriaMesh(mean_v, faces)
        write_vtk(str(OUT_DIR / f"mean_surface_{hemi}.vtk"), mean_v, faces)

        # --- signed normal displacement from mean ---
        normals = vertex_normals_from_faces(mean_v, faces)        # (N, 3)
        disp = np.einsum("svd,vd->sv", V - mean_v[None], normals) # (S, N)

        # --- log per-vertex area ratio ---
        a_mean = vertex_lumped_area(mean_mesh)
        log_jac = np.empty((S, N), dtype=np.float64)
        for i in range(S):
            a_s = vertex_lumped_area(TriaMesh(V[i], faces))
            log_jac[i] = np.log(a_s / a_mean)

        np.save(OUT_DIR / f"disp_{hemi}.npy", disp.astype(np.float32))
        np.save(OUT_DIR / f"logjac_{hemi}.npy", log_jac.astype(np.float32))
        sessions.to_csv(OUT_DIR / f"sessions_{hemi}.csv", index=False)

        print(f"  disp    : mean |{np.abs(disp).mean():.3f}| mm, "
              f"range [{disp.min():.2f}, {disp.max():.2f}]")
        print(f"  log-jac : SD {log_jac.std():.3f}, "
              f"range [{log_jac.min():.2f}, {log_jac.max():.2f}]")
        print(f"  wrote disp_{hemi}.npy, logjac_{hemi}.npy, "
              f"mean_surface_{hemi}.vtk, sessions_{hemi}.csv\n")

    print("Done.")


if __name__ == "__main__":
    main()
