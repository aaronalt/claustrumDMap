"""
Regenerate zone_{total,do,io,dval}_vs_groupdiff scalars on the cognitive
overlap VTK with a SINGLE, consistent HC-vs-22q group mask across all four
columns.

The earlier mean_surface_{hemi}_cog_overlap.vtk shipped four zone scalars
whose implied group masks differed wildly per column (211 to 4445 verts on
LH) -- the generator was lost and the per-column "group" was inconsistent.

This script defines:
  Group mask   = sig_cluster_cft01 from
                 shape_features/cluster_perm/vertex_stats_first_hc22q_{hemi}.csv
                 (one fixed mask per hemisphere, identical across columns)
  Cog masks    = sig_cluster_cft01 from
                 vertex_stats_{tag}_22q_{hemi}.csv where tag is:
                   total -> exec_DigitSpRA
                   do    -> exec_DigitSpRA_DO
                   io    -> exec_DigitSpRA_IO
                   dval  -> exec_CPT_Dval

Zone encoding (matches cognitive_zone_decomposition.py:180-182):
  0 = neither, 1 = group only (blue), 2 = cog only (orange), 3 = overlap (red)

Output: shape_features/cognitive/mean_surface_{hemi}_cog_overlap_consistent.vtk
(Original cog_overlap.vtk is left untouched.)
"""

from pathlib import Path
import numpy as np
import pandas as pd

REPO      = Path(__file__).resolve().parent.parent.parent
SHAPE_DIR = REPO / "shape_features"
COG_DIR   = SHAPE_DIR / "cognitive"
CLUST_DIR = SHAPE_DIR / "cluster_perm"

COLUMNS = {
    "total": "exec_DigitSpRA",
    "do":    "exec_DigitSpRA_DO",
    "io":    "exec_DigitSpRA_IO",
    "dval":  "exec_CPT_Dval",
}

def read_vtk_polydata(path):
    lines = Path(path).read_text().splitlines()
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
        fh.write("# vtk DataFile Version 2.0\ncog overlap (consistent group)\nASCII\n")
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

def load_sig(csv_path, n_vert):
    df = pd.read_csv(csv_path)
    assert len(df) == n_vert, f"{csv_path}: {len(df)} rows, expected {n_vert}"
    return df["sig_cluster_cft01"].to_numpy().astype(bool), df["t_stat"].to_numpy()

def main():
    for hemi in ["lh", "rh"]:
        mesh = SHAPE_DIR / f"mean_surface_{hemi}.vtk"
        v, f = read_vtk_polydata(mesh)
        n = v.shape[0]

        hc_csv = CLUST_DIR / f"vertex_stats_first_hc22q_{hemi}.csv"
        sig_hc, t_hc = load_sig(hc_csv, n)
        print(f"\n{hemi.upper()}  group mask (sig_hc22q) = {int(sig_hc.sum())} verts")

        scalars = [
            ("sig_hc22q", sig_hc.astype(np.float32)),
            ("t_hc22q",   t_hc.astype(np.float32)),
        ]

        for col, tag in COLUMNS.items():
            cog_csv = COG_DIR / f"vertex_stats_{tag}_22q_{hemi}.csv"
            sig_cog, t_cog = load_sig(cog_csv, n)

            zone = np.zeros(n, dtype=np.float32)
            zone[sig_hc & ~sig_cog] = 1.0   # group only  (blue)
            zone[~sig_hc & sig_cog] = 2.0   # cog only    (orange)
            zone[sig_hc &  sig_cog] = 3.0   # overlap     (red)

            print(f"  {col:5s} ({tag}): cog={int(sig_cog.sum()):4d}  "
                  f"z1={int((zone==1).sum()):4d}  z2={int((zone==2).sum()):4d}  "
                  f"z3={int((zone==3).sum()):4d}")

            scalars.append((f"zone_{col}_vs_groupdiff", zone))
            scalars.append((f"sig_{tag}_22q",   sig_cog.astype(np.float32)))
            scalars.append((f"t_{tag}_22q",     t_cog.astype(np.float32)))

        out = COG_DIR / f"mean_surface_{hemi}_cog_overlap_consistent.vtk"
        write_vtk_scalars(out, v, f, scalars)
        print(f"  wrote {out}")

if __name__ == "__main__":
    main()
