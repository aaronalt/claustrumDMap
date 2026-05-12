"""
Generate 4-color conjunction maps showing the spatial agreement/disagreement
between digit span and CPT D' t-statistics in the claustrum.

Categories (for vertices where |t| > t_thresh in either map):
  1 = DS+ and CPT+  (both outward)         -> red
  2 = DS- and CPT-  (both inward)          -> blue
  3 = DS+ but CPT-  (DS out, CPT in)       -> purple
  4 = DS- but CPT+  (DS in, CPT out)       -> yellow
  0 = neither above threshold              -> grey

Output: VTK files with conjunction label as scalar, per hemisphere and per
digit-span variant (Total, DO, IO). Uses cptsubsample versions of digit span
so the sample is matched to CPT (N=107/101).

Usage:
  python visualize_digitspan_cpt_conjunction.py [--t-thresh 2.6]
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path

REPO      = Path(__file__).resolve().parent.parent.parent
SHAPE_DIR = REPO / "shape_features"
COG_DIR   = SHAPE_DIR / "cognitive"
HEMIS     = ["lh", "rh"]

DS_VARIANTS = {
    "total": "exec_DigitSpRA_22q_cptsubsample",
    "do":    "exec_DigitSpRA_DO_22q_cptsubsample",
    "io":    "exec_DigitSpRA_IO_22q_cptsubsample",
}
CPT_TAG = "exec_CPT_Dval_22q"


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
        fh.write("# vtk DataFile Version 2.0\nDS-CPT conjunction\nASCII\n")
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


def conjunction_label(t_ds, t_cpt, t_thresh):
    ds_pos  = t_ds  >  t_thresh
    ds_neg  = t_ds  < -t_thresh
    cpt_pos = t_cpt >  t_thresh
    cpt_neg = t_cpt < -t_thresh
    label = np.zeros_like(t_ds, dtype=np.float32)
    label[ds_pos & cpt_pos] = 1
    label[ds_neg & cpt_neg] = 2
    label[ds_pos & cpt_neg] = 3
    label[ds_neg & cpt_pos] = 4
    return label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t-thresh", type=float, default=2.6,
                    help="Absolute t threshold for inclusion (default ~cft01)")
    args = ap.parse_args()

    for hemi in HEMIS:
        v, f = read_vtk_polydata(SHAPE_DIR / f"mean_surface_{hemi}.vtk")
        cpt = pd.read_csv(COG_DIR / f"vertex_stats_{CPT_TAG}_{hemi}.csv")
        t_cpt = cpt["t_stat"].to_numpy()

        for variant, ds_tag in DS_VARIANTS.items():
            ds = pd.read_csv(COG_DIR / f"vertex_stats_{ds_tag}_{hemi}.csv")
            t_ds = ds["t_stat"].to_numpy()

            label = conjunction_label(t_ds, t_cpt, args.t_thresh)

            counts = {int(k): int((label == k).sum())
                      for k in [0, 1, 2, 3, 4]}
            print(f"{hemi.upper()} {variant}: "
                  f"both+={counts[1]}, both-={counts[2]}, "
                  f"DS+/CPT-={counts[3]}, DS-/CPT+={counts[4]}, "
                  f"none={counts[0]}")

            out = COG_DIR / f"conjunction_{variant}_vs_cpt_{hemi}.vtk"
            write_vtk_scalars(out, v, f, [
                ("conjunction", label),
                ("t_digitspan", t_ds.astype(np.float32)),
                ("t_cpt",       t_cpt.astype(np.float32)),
            ])
            print(f"  wrote {out}")


if __name__ == "__main__":
    main()
