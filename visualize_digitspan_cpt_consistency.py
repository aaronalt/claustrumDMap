"""
Compute directional consistency maps showing how each digit span variant
(Total, IO, DO) relates directionally to the full set of CPT-II scores
(Dval, Cval, Oval, Hval, Vval) at each claustrum vertex.

For each vertex where |t_digitspan| > t_thresh:
  consistency = (# CPTs same-sign with DS) - (# CPTs opposite-sign with DS)
  range = [-5, +5]
   +5 = fully aligned with all CPTs (shared attentional substrate)
   -5 = fully dissociated from all CPTs (independent signal)
    0 = mixed or no above-threshold CPT overlap

Outputs to ../shape_features/cognitive/ as:
  consistency_{variant}_{hemi}.vtk     — main consistency scalar
Also bundles the per-CPT conjunction labels (5 scalars) into the same VTK
so users can inspect individual CPT relationships if desired.

Usage:
  python visualize_digitspan_cpt_consistency.py [--t-thresh 2.6]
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
CPT_SCORES = ["Dval", "Cval", "Oval", "Hval", "Vval"]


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
        fh.write("# vtk DataFile Version 2.0\nDS-CPT consistency\nASCII\n")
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t-thresh", type=float, default=2.6,
                    help="Absolute t threshold for inclusion (default ~cft01)")
    args = ap.parse_args()
    t_th = args.t_thresh

    for hemi in HEMIS:
        v, f = read_vtk_polydata(SHAPE_DIR / f"mean_surface_{hemi}.vtk")

        cpt_t = {}
        for cpt in CPT_SCORES:
            csv = COG_DIR / f"vertex_stats_exec_CPT_{cpt}_22q_{hemi}.csv"
            if not csv.exists():
                print(f"  WARNING: missing {csv}, skipping {cpt}")
                continue
            cpt_t[cpt] = pd.read_csv(csv)["t_stat"].to_numpy()

        for variant, ds_tag in DS_VARIANTS.items():
            ds_csv = COG_DIR / f"vertex_stats_{ds_tag}_{hemi}.csv"
            t_ds = pd.read_csv(ds_csv)["t_stat"].to_numpy()
            ds_active = np.abs(t_ds) > t_th
            n_vert = len(t_ds)

            same_count = np.zeros(n_vert, dtype=np.int32)
            opp_count  = np.zeros(n_vert, dtype=np.int32)

            per_cpt_label = {}
            for cpt, t_cpt in cpt_t.items():
                cpt_active = np.abs(t_cpt) > t_th
                both_active = ds_active & cpt_active
                same = both_active & (np.sign(t_ds) == np.sign(t_cpt))
                opp  = both_active & (np.sign(t_ds) != np.sign(t_cpt))
                same_count += same.astype(np.int32)
                opp_count  += opp.astype(np.int32)

                label = np.zeros(n_vert, dtype=np.float32)
                ds_pos  = t_ds > t_th
                ds_neg  = t_ds < -t_th
                cpt_pos = t_cpt > t_th
                cpt_neg = t_cpt < -t_th
                label[ds_pos & cpt_pos] = 1
                label[ds_neg & cpt_neg] = 2
                label[ds_pos & cpt_neg] = 3
                label[ds_neg & cpt_pos] = 4
                per_cpt_label[cpt] = label

            consistency = (same_count - opp_count).astype(np.float32)
            consistency[~ds_active] = 0

            print(f"{hemi.upper()} {variant}: ds_active={ds_active.sum()} verts | "
                  f"consistency dist: "
                  f"-5={int((consistency==-5).sum())} "
                  f"-4={int((consistency==-4).sum())} "
                  f"-3={int((consistency==-3).sum())} "
                  f"-2={int((consistency==-2).sum())} "
                  f"-1={int((consistency==-1).sum())} "
                  f" 0={int((consistency==0).sum() - (~ds_active).sum())} "
                  f"+1={int((consistency==1).sum())} "
                  f"+2={int((consistency==2).sum())} "
                  f"+3={int((consistency==3).sum())} "
                  f"+4={int((consistency==4).sum())} "
                  f"+5={int((consistency==5).sum())}")

            scalars = [
                ("consistency", consistency),
                ("same_count",  same_count.astype(np.float32)),
                ("opp_count",   opp_count.astype(np.float32)),
                ("t_digitspan", t_ds.astype(np.float32)),
            ]
            for cpt, label in per_cpt_label.items():
                scalars.append((f"conj_{cpt}", label))

            out = COG_DIR / f"consistency_{variant}_{hemi}.vtk"
            write_vtk_scalars(out, v, f, scalars)
            print(f"  wrote {out}")


if __name__ == "__main__":
    main()
