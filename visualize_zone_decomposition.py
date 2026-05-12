"""
Three-zone spatial decomposition of claustrum deformation.

Zone 0 (gray):   neither HC-vs-22q nor psychosis significant
Zone 1 (blue):   HC-vs-22q only — general 22q deformation
Zone 2 (red):    psychosis only — psychosis-specific deformation
Zone 3 (yellow): conjunction — significant in both

Writes one VTK per hemisphere with:
  zone              categorical (0/1/2/3) for the decomposition
  disp_22q_t        HC-vs-22q t-statistic (continuous, for context)
  disp_psychosis_t  psychosis t-statistic (strongest outcome per vertex)
  disp_22q_mm       HC-vs-22q mean displacement difference (mm)
  disp_psychosis_mm psychosis mean displacement difference (mm)

Outputs:
  ../shape_features/psychosis/mean_surface_{hemi}_zones.vtk
"""

from pathlib import Path
import numpy as np
import pandas as pd

REPO      = Path(__file__).resolve().parent.parent.parent
SHAPE_DIR = REPO / "shape_features"
PSYCH_DIR = SHAPE_DIR / "psychosis"
HEMIS     = ["lh", "rh"]

PSYCHOSIS_OUTCOMES = [
    "SCI_DI_Psychose_lifetime",
    "schizo_or_psychose",
    "schizo_or_psychose_or_schizoaff",
]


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
        fh.write("claustrum zone decomposition\n")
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
    print(f"  wrote {Path(path).name}  ({len(scalars)} scalars)")


def main():
    for hemi in HEMIS:
        print(f"\n=== {hemi.upper()} ===")
        mesh_fp = SHAPE_DIR / f"mean_surface_{hemi}.vtk"
        if not mesh_fp.exists():
            print(f"  missing {mesh_fp.name}, skipping")
            continue

        v, f = read_vtk_polydata(mesh_fp)
        n_vert = v.shape[0]

        # --- HC vs 22q ---
        hc_fp = SHAPE_DIR / f"vertex_stats_disp_{hemi}.csv"
        hc = pd.read_csv(hc_fp)
        hc_sig = hc["p_fdr"].to_numpy() < 0.05
        hc_t = hc["t_group"].to_numpy()
        hc_diff = (hc["mean_22q"] - hc["mean_HC"]).to_numpy()

        # --- Psychosis: union of FDR masks, strongest t per vertex ---
        psych_any = np.zeros(n_vert, dtype=bool)
        psych_t_best = np.zeros(n_vert, dtype=np.float64)
        psych_diff_best = np.zeros(n_vert, dtype=np.float64)
        psych_p_best = np.ones(n_vert, dtype=np.float64)

        for oc in PSYCHOSIS_OUTCOMES:
            fp = PSYCH_DIR / f"vertex_stats_disp_{hemi}_{oc}.csv"
            if not fp.exists():
                continue
            d = pd.read_csv(fp)
            sig = d["p_fdr"].to_numpy() < 0.05
            psych_any |= sig

            t = d["t_stat"].to_numpy()
            p = d["p_raw"].to_numpy()
            diff = (d["mean_1"] - d["mean_0"]).to_numpy()

            # Keep the strongest (smallest p) result per vertex
            better = p < psych_p_best
            psych_t_best[better] = t[better]
            psych_diff_best[better] = diff[better]
            psych_p_best[better] = p[better]

        # --- Zone assignment ---
        zone = np.zeros(n_vert, dtype=np.float32)
        zone[hc_sig & ~psych_any] = 1.0   # 22q only
        zone[~hc_sig & psych_any] = 2.0   # psychosis only
        zone[hc_sig & psych_any]  = 3.0   # conjunction

        n0 = int((zone == 0).sum())
        n1 = int((zone == 1).sum())
        n2 = int((zone == 2).sum())
        n3 = int((zone == 3).sum())
        print(f"  Zone 0 (neither):        {n0}  ({100*n0/n_vert:.1f}%)")
        print(f"  Zone 1 (22q only):       {n1}  ({100*n1/n_vert:.1f}%)")
        print(f"  Zone 2 (psychosis only): {n2}  ({100*n2/n_vert:.1f}%)")
        print(f"  Zone 3 (conjunction):    {n3}  ({100*n3/n_vert:.1f}%)")

        scalars = [
            ("zone",              zone),
            ("disp_22q_t",        hc_t.astype(np.float32)),
            ("disp_22q_mm",       hc_diff.astype(np.float32)),
            ("disp_psychosis_t",  psych_t_best.astype(np.float32)),
            ("disp_psychosis_mm", psych_diff_best.astype(np.float32)),
        ]

        out_fp = PSYCH_DIR / f"mean_surface_{hemi}_zones.vtk"
        write_vtk_scalars(out_fp, v, f, scalars)

    print("\nDone.")
    print("\nViewing in FSLeyes / ParaView:")
    print("  1. Load mean_surface_{hemi}_zones.vtk")
    print("  2. Select 'zone' scalar")
    print("  3. Use a discrete/categorical colormap with 4 colors:")
    print("       0 = gray    (neither)")
    print("       1 = blue    (22q only)")
    print("       2 = red     (psychosis only)")
    print("       3 = yellow  (conjunction)")
    print("  4. Toggle to disp_psychosis_t or disp_22q_t for")
    print("     continuous t-maps within each zone")


if __name__ == "__main__":
    main()
