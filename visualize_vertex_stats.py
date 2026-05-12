"""
Csernansky Fig. 3-style deformation maps.

Reads per-vertex stats CSVs and writes legacy VTK POLYDATA files with
POINT_DATA scalars. Load in FSLeyes: File → Add overlay → select .vtk,
then switch scalar in the overlay list.

Inputs:
  ../shape_features/mean_surface_{hemi}.vtk
  ../shape_features/vertex_stats_disp_{hemi}.csv
  ../shape_features/vertex_stats_logjac_{hemi}.csv

Outputs (../shape_features/):
  mean_surface_{hemi}_colored.vtk   — one scalar per POINT_DATA block:
    disp_mm             signed displacement 22q - HC (mm)
    disp_mm_clipped     clipped +-0.75 mm (Csernansky range)
    disp_t              t-statistic (group)
    disp_t_fdr          t-stat, non-significant vertices zeroed
    disp_neglog10p      -log10(p_fdr)
    logjac_t            log-Jacobian t-stat
    logjac_t_fdr        log-Jacobian t-stat, FDR-masked
"""

from pathlib import Path
import numpy as np
import pandas as pd

REPO      = Path(__file__).resolve().parent.parent.parent
SHAPE_DIR = REPO / "shape_features"
HEMIS     = ["lh", "rh"]


def read_vtk_polydata(path):
    """Read ASCII VTK POLYDATA written by compute_displacement_jacobian.py."""
    with open(path) as fh:
        lines = fh.readlines()

    i = 0
    while not lines[i].startswith("POINTS"):
        i += 1
    n_pts = int(lines[i].split()[1])
    i += 1

    pts = []
    while len(pts) < n_pts * 3:          # need 3 floats per vertex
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
    """
    Write ASCII VTK POLYDATA with multiple POINT_DATA scalar arrays.
    scalars: list of (name, array) pairs — names must be alphanumeric + underscore.
    """
    n_pts  = v.shape[0]
    n_poly = f.shape[0]

    with open(path, "w") as fh:
        # Header
        fh.write("# vtk DataFile Version 2.0\n")
        fh.write("claustrum group mean surface\n")
        fh.write("ASCII\n")
        fh.write("DATASET POLYDATA\n")

        # Geometry
        fh.write(f"POINTS {n_pts} float\n")
        for p in v:
            fh.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")

        fh.write(f"POLYGONS {n_poly} {n_poly * 4}\n")
        for t in f:
            fh.write(f"3 {t[0]} {t[1]} {t[2]}\n")

        # Scalar point data
        fh.write(f"\nPOINT_DATA {n_pts}\n")
        for name, arr in scalars:
            assert len(arr) == n_pts, \
                f"scalar '{name}' has {len(arr)} values, expected {n_pts}"
            fh.write(f"SCALARS {name} float 1\n")
            fh.write("LOOKUP_TABLE default\n")
            for x in arr:
                fh.write(f"{float(x):.6g}\n")

    print(f"  wrote {Path(path).name}  ({n_pts} vertices, "
          f"{n_poly} faces, {len(scalars)} scalars)")


def main():
    for hemi in HEMIS:
        print(f"\n=== {hemi.upper()} ===")
        mesh_fp = SHAPE_DIR / f"mean_surface_{hemi}.vtk"
        disp_fp = SHAPE_DIR / f"vertex_stats_disp_{hemi}.csv"
        jac_fp  = SHAPE_DIR / f"vertex_stats_logjac_{hemi}.csv"

        if not mesh_fp.exists():
            print(f"  missing {mesh_fp.name}, skipping")
            continue

        v, f = read_vtk_polydata(mesh_fp)
        print(f"  mesh: {v.shape[0]} vertices, {f.shape[0]} faces")

        scalars = []

        if disp_fp.exists():
            d   = pd.read_csv(disp_fp)
            diff = (d["mean_22q"] - d["mean_HC"]).to_numpy()
            t    = d["t_group"].to_numpy()
            pfdr = d["p_fdr"].to_numpy()
            sig  = pfdr < 0.05

            scalars += [
                ("disp_mm",         diff),
                ("disp_mm_clipped", np.clip(diff, -0.75, 0.75)),
                ("disp_t",          -t),
                ("disp_t_fdr",      np.where(sig, -t, 0.0)),
                ("disp_neglog10p",  -np.log10(np.clip(pfdr, 1e-20, 1.0))),
            ]
            print(f"  disp: {sig.sum()} / {len(sig)} vertices FDR<0.05")

        if jac_fp.exists():
            j    = pd.read_csv(jac_fp)
            t_j  = j["t_group"].to_numpy()
            sig_j = j["p_fdr"].to_numpy() < 0.05

            scalars += [
                ("logjac_t",     t_j),
                ("logjac_t_fdr", np.where(sig_j, t_j, 0.0)),
            ]
            print(f"  logjac: {sig_j.sum()} / {len(sig_j)} vertices FDR<0.05")

        if not scalars:
            print("  no stats CSVs found, skipping")
            continue

        out = SHAPE_DIR / f"mean_surface_{hemi}_colored.vtk"
        write_vtk_scalars(out, v, f, scalars)

    print("\nDone. In FSLeyes: File → Add overlay → select the .vtk file.")
    print("Switch scalar in the overlay list (disp_t_fdr recommended).")


if __name__ == "__main__":
    main()
