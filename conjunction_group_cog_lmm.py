"""
Build 8-category conjunction maps over three effects:
  G = HC-vs-22q group difference (cluster_perm)
  C = within-22q Digit Span Total association
  L = group-by-age LMM interaction (longitudinal)

Encoding (per vertex):
  0 = none            (white)
  1 = G only          (blue)
  2 = C only          (orange)
  3 = L only          (green)
  4 = G & C           (purple)
  5 = G & L           (teal)
  6 = C & L           (yellow)
  7 = G & C & L       (red)  -- triple convergence; the headline finding

Group mask: sig_cluster_cft01 from
  shape_features/cluster_perm/vertex_stats_first_hc22q_{hemi}.csv
Cog mask:   sig_cluster_cft01 from
  shape_features/cognitive/vertex_stats_exec_DigitSpRA_22q_{hemi}.csv
LMM mask:   cluster_p < 0.05 from
  shape_features/lmm/vertex_stats_groupXage_{hemi}.csv

Output: shape_features/cognitive/mean_surface_{hemi}_conjunction_GCL.vtk
"""

from pathlib import Path
import numpy as np
import pandas as pd

REPO      = Path(__file__).resolve().parent.parent.parent
SHAPE_DIR = REPO / "shape_features"
COG_DIR   = SHAPE_DIR / "cognitive"
CLUST_DIR = SHAPE_DIR / "cluster_perm"
LMM_DIR   = SHAPE_DIR / "lmm"

COG_TAG   = "exec_DigitSpRA"   # Digit Span Total
LMM_ALPHA = 0.05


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
        fh.write("# vtk DataFile Version 2.0\nG/C/L conjunction (DigitSpan Total)\nASCII\n")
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


def conjunction_code(g, c, l):
    code = np.zeros(len(g), dtype=np.float32)
    code[ g & ~c & ~l] = 1
    code[~g &  c & ~l] = 2
    code[~g & ~c &  l] = 3
    code[ g &  c & ~l] = 4
    code[ g & ~c &  l] = 5
    code[~g &  c &  l] = 6
    code[ g &  c &  l] = 7
    return code


def main():
    for hemi in ["lh", "rh"]:
        v, f = read_vtk_polydata(SHAPE_DIR / f"mean_surface_{hemi}.vtk")
        n = v.shape[0]

        g_df = pd.read_csv(CLUST_DIR / f"vertex_stats_first_hc22q_{hemi}.csv")
        sig_g = g_df["sig_cluster_cft01"].astype(bool).to_numpy()
        t_g   = g_df["t_stat"].to_numpy().astype(np.float32)

        c_df = pd.read_csv(COG_DIR / f"vertex_stats_{COG_TAG}_22q_{hemi}.csv")
        sig_c = c_df["sig_cluster_cft01"].astype(bool).to_numpy()
        t_c   = c_df["t_stat"].to_numpy().astype(np.float32)

        l_df = pd.read_csv(LMM_DIR / f"vertex_stats_groupXage_{hemi}.csv")
        sig_l = (l_df["cluster_p"] < LMM_ALPHA).to_numpy()
        t_l   = l_df["t_stat"].to_numpy().astype(np.float32)

        code = conjunction_code(sig_g, sig_c, sig_l)
        counts = {k: int((code == k).sum()) for k in range(8)}

        print(f"\n{hemi.upper()}: |G|={int(sig_g.sum())}  |C|={int(sig_c.sum())}  |L|={int(sig_l.sum())}")
        print(f"  conjunction codes:")
        print(f"    0 none:  {counts[0]:5d}")
        print(f"    1 G:     {counts[1]:5d}")
        print(f"    2 C:     {counts[2]:5d}")
        print(f"    3 L:     {counts[3]:5d}")
        print(f"    4 G+C:   {counts[4]:5d}")
        print(f"    5 G+L:   {counts[5]:5d}")
        print(f"    6 C+L:   {counts[6]:5d}")
        print(f"    7 G+C+L: {counts[7]:5d}  <-- triple convergence")

        scalars = [
            ("conj_GCL", code),
            ("sig_group", sig_g.astype(np.float32)),
            ("sig_cog",   sig_c.astype(np.float32)),
            ("sig_lmm",   sig_l.astype(np.float32)),
            ("t_group",   t_g),
            ("t_cog",     t_c),
            ("t_lmm",     t_l),
        ]

        out = COG_DIR / f"mean_surface_{hemi}_conjunction_GCL.vtk"
        write_vtk_scalars(out, v, f, scalars)
        print(f"  wrote {out}")


if __name__ == "__main__":
    main()
