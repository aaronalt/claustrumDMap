"""
Zone VTKs: DigitSpRA significant clusters vs psychosis significant clusters.

Zone encoding (cft01, cluster p<0.05):
  0 = neither                 (gray)
  1 = DigitSpRA only          (blue)  — shape-WM link, no psychosis overlap
  2 = psychosis only          (orange) — shouldn't exist given containment
  3 = conjunction             (yellow) — shared shape signature

Psychosis groups included (all 3 that survived cluster perm):
  schizo_or_psychose, schizo_or_psychose_or_schizoaff, SCI_DI_Psychose_lifetime

An additional scalar `n_psy_groups` counts how many of the 3 groups are
significant at each vertex (0–3), letting you identify the most
replicable conjunction region.

Outputs to ../shape_features/cognitive/:
  mean_surface_{hemi}_zones_digitspan_vs_psychosis_clust_perm.vtk
  mean_surface_{hemi}_zones_digitspan_vs_psychosis_clust_perm_rgb.vtk
"""

from pathlib import Path
import numpy as np
import pandas as pd

REPO      = Path(__file__).resolve().parent.parent.parent
SHAPE_DIR = REPO / "shape_features"
COG_DIR   = SHAPE_DIR / "cognitive"
PSY_DIR   = SHAPE_DIR / "psychosis_clust_perm"
HEMIS     = ["lh", "rh"]

PSY_GROUPS = [
    "SIPS_group_stable_1_prog_0",
    "PPS_pos_neg",
    "SCI_DI_symtomes_psychotiques_lifetime",
    "SCI_DI_Hallucination_lifetime",
    "SCI_DI_Delire_lifetime",
    "schizo_or_psychose",
    "schizo_or_psychose_or_schizoaff",
    "SCI_DI_Schizophrenie_lifetime",
    "SCI_DI_Psychose_lifetime",
    "SCI_DI_Schizoaffective_lifetime",
]

ZONE_COLORS = {
    0: (0.65, 0.65, 0.65),   # gray   — neither
    1: (0.20, 0.40, 0.90),   # blue   — DigitSpRA only
    2: (0.95, 0.50, 0.10),   # orange — psychosis only
    3: (1.00, 0.85, 0.10),   # yellow — conjunction
}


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
        fh.write("# vtk DataFile Version 2.0\n")
        fh.write("digitspan vs psychosis zone overlap\n")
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
            fh.write(f"SCALARS {name} float 1\n")
            fh.write("LOOKUP_TABLE default\n")
            for x in arr:
                fh.write(f"{float(x):.6g}\n")


def write_vtk_rgb(path, v, f, zone, extra_scalars):
    n_pts, n_poly = v.shape[0], f.shape[0]
    with open(path, "w") as fh:
        fh.write("# vtk DataFile Version 2.0\n")
        fh.write("digitspan vs psychosis zone RGB\n")
        fh.write("ASCII\n")
        fh.write("DATASET POLYDATA\n")
        fh.write(f"POINTS {n_pts} float\n")
        for p in v:
            fh.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
        fh.write(f"POLYGONS {n_poly} {n_poly * 4}\n")
        for t in f:
            fh.write(f"3 {t[0]} {t[1]} {t[2]}\n")
        fh.write(f"\nPOINT_DATA {n_pts}\n")

        fh.write("COLOR_SCALARS zone_rgb 3\n")
        for z in zone:
            r, g, b = ZONE_COLORS[int(z)]
            fh.write(f"{r:.3f} {g:.3f} {b:.3f}\n")

        fh.write("SCALARS zone float 1\n")
        fh.write("LOOKUP_TABLE default\n")
        for z in zone:
            fh.write(f"{float(z):.0f}\n")

        for name, arr in extra_scalars.items():
            fh.write(f"SCALARS {name} float 1\n")
            fh.write("LOOKUP_TABLE default\n")
            for x in arr:
                fh.write(f"{float(x):.6g}\n")


def load_sig(csv_path, n_vert, col="sig_cluster_cft01"):
    if not csv_path.exists():
        print(f"  WARNING: {csv_path.name} not found")
        return None
    df = pd.read_csv(csv_path)
    return df[col].to_numpy().astype(bool)


def main():
    for hemi in HEMIS:
        print(f"\n=== {hemi.upper()} ===")

        v, f = read_vtk_polydata(SHAPE_DIR / f"mean_surface_{hemi}.vtk")
        n_vert = v.shape[0]

        # DigitSpRA (within 22q)
        sig_dig = load_sig(COG_DIR / f"vertex_stats_exec_DigitSpRA_22q_{hemi}.csv", n_vert)
        if sig_dig is None:
            continue
        dig_df = pd.read_csv(COG_DIR / f"vertex_stats_exec_DigitSpRA_22q_{hemi}.csv")
        t_dig  = dig_df["t_stat"].to_numpy().astype(np.float32)

        # One zone VTK per psychosis group
        for grp in PSY_GROUPS:
            fp = PSY_DIR / f"vertex_stats_{grp}_{hemi}.csv"
            sig_psy = load_sig(fp, n_vert)
            if sig_psy is None:
                continue

            psy_df = pd.read_csv(fp)
            t_psy  = psy_df["t_stat"].to_numpy().astype(np.float32)

            zone = np.zeros(n_vert, dtype=np.float32)
            zone[sig_dig  & ~sig_psy] = 1.0   # DigitSpRA only
            zone[~sig_dig &  sig_psy] = 2.0   # psychosis only
            zone[sig_dig  &  sig_psy] = 3.0   # conjunction

            for z_val, label in [(0, "neither"), (1, "DigitSpRA only"),
                                 (2, "psychosis only"), (3, "conjunction")]:
                n = int((zone == z_val).sum())
                print(f"  [{grp}] Zone {z_val} ({label}): {n} ({100*n/n_vert:.1f}%)")

            tag = f"digitspan_vs_{grp}"

            scalars = [
                ("zone", zone),
                ("sig_digitspan", sig_dig.astype(np.float32)),
                ("sig_psychosis", sig_psy.astype(np.float32)),
                ("t_digitspan", t_dig),
                ("t_psychosis", t_psy),
            ]
            write_vtk_scalars(
                COG_DIR / f"mean_surface_{hemi}_zones_{tag}.vtk",
                v, f, scalars)

            extra = {
                "sig_digitspan": sig_dig.astype(np.float32),
                "sig_psychosis": sig_psy.astype(np.float32),
                "t_digitspan":   t_dig,
                "t_psychosis":   t_psy,
            }
            write_vtk_rgb(
                COG_DIR / f"mean_surface_{hemi}_zones_{tag}_rgb.vtk",
                v, f, zone, extra)

            print(f"  Written: mean_surface_{hemi}_zones_{tag}[_rgb].vtk\n")

    print(f"\nDone. Zone VTKs in {COG_DIR}/")
    print("Zone colors: gray=neither, blue=DigitSpRA only, "
          "orange=psychosis only, yellow=conjunction")


if __name__ == "__main__":
    main()
