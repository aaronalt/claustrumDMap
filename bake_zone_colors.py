"""
Write zone-decomposition VTKs with baked-in RGB colors.

Instead of a scalar that needs a discrete colormap, writes COLOR_SCALARS
which Slicer/ParaView render directly as vertex colors. No colormap needed.

Zone colors:
  0 = gray     (0.65, 0.65, 0.65)
  1 = blue     (0.20, 0.40, 0.90)  — 22q only
  2 = red      (0.90, 0.20, 0.20)  — psychosis only
  3 = yellow   (1.00, 0.85, 0.10)  — conjunction

Also writes separate binary scalars (zone_22q_only, zone_psychosis_only,
zone_conjunction) so you can toggle them as overlays.

Inputs:
  ../shape_features/cluster_perm/mean_surface_{hemi}_zones_cluster.vtk

Outputs:
  ../shape_features/cluster_perm/mean_surface_{hemi}_zones_rgb.vtk
"""

from pathlib import Path
import numpy as np
import pandas as pd

REPO      = Path(__file__).resolve().parent.parent.parent
SHAPE_DIR = REPO / "shape_features"
CLUST_DIR = SHAPE_DIR / "cluster_perm"
HEMIS     = ["lh", "rh"]

ZONE_COLORS = {
    0: (0.65, 0.65, 0.65),   # gray — neither
    1: (0.20, 0.40, 0.90),   # blue — 22q only
    2: (0.90, 0.20, 0.20),   # red  — psychosis only
    3: (1.00, 0.85, 0.10),   # yellow — conjunction
}

ZONE_NAMES = {
    0: "neither",
    1: "22q_only",
    2: "psychosis_only",
    3: "conjunction",
}


def read_vtk_with_scalars(path):
    """Read VTK polydata including POINT_DATA scalars."""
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
    f = np.asarray(faces, dtype=np.int32)

    # Read scalars
    scalars = {}
    while i < len(lines):
        if lines[i].startswith("SCALARS"):
            name = lines[i].split()[1]
            i += 1  # skip LOOKUP_TABLE line
            i += 1
            vals = []
            while len(vals) < n_pts:
                vals.extend(float(x) for x in lines[i].split())
                i += 1
            scalars[name] = np.asarray(vals)
        else:
            i += 1

    return v, f, scalars


def write_vtk_rgb(path, v, f, zone, extra_scalars):
    """Write VTK with COLOR_SCALARS (direct RGB) and additional float scalars."""
    n_pts = v.shape[0]
    n_poly = f.shape[0]

    with open(path, "w") as fh:
        fh.write("# vtk DataFile Version 2.0\n")
        fh.write("claustrum zone decomposition with baked RGB\n")
        fh.write("ASCII\n")
        fh.write("DATASET POLYDATA\n")

        fh.write(f"POINTS {n_pts} float\n")
        for p in v:
            fh.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")

        fh.write(f"POLYGONS {n_poly} {n_poly * 4}\n")
        for t in f:
            fh.write(f"3 {t[0]} {t[1]} {t[2]}\n")

        fh.write(f"\nPOINT_DATA {n_pts}\n")

        # COLOR_SCALARS: direct RGB, rendered without a lookup table
        fh.write("COLOR_SCALARS zone_rgb 3\n")
        for z in zone:
            r, g, b = ZONE_COLORS[int(z)]
            fh.write(f"{r:.3f} {g:.3f} {b:.3f}\n")

        # Zone as integer scalar (for reference)
        fh.write(f"SCALARS zone float 1\n")
        fh.write("LOOKUP_TABLE default\n")
        for z in zone:
            fh.write(f"{float(z):.0f}\n")

        # Individual zone masks
        for z_val, z_name in ZONE_NAMES.items():
            if z_val == 0:
                continue
            fh.write(f"SCALARS zone_{z_name} float 1\n")
            fh.write("LOOKUP_TABLE default\n")
            for z in zone:
                fh.write(f"{1.0 if int(z) == z_val else 0.0}\n")

        # Extra scalars (t-maps etc)
        for name, arr in extra_scalars.items():
            fh.write(f"SCALARS {name} float 1\n")
            fh.write("LOOKUP_TABLE default\n")
            for x in arr:
                fh.write(f"{float(x):.6g}\n")


def main():
    for hemi in HEMIS:
        fp = CLUST_DIR / f"mean_surface_{hemi}_zones_cluster.vtk"
        if not fp.exists():
            print(f"[{hemi}] missing {fp.name}, skipping")
            continue

        v, f, scalars = read_vtk_with_scalars(fp)
        zone = scalars.pop("zone")
        n_vert = len(zone)

        # Print zone counts
        print(f"\n{hemi.upper()}:")
        for z_val, z_name in ZONE_NAMES.items():
            n = int((zone == z_val).sum())
            print(f"  Zone {z_val} ({z_name}): {n} ({100*n/n_vert:.1f}%)")

        out_fp = CLUST_DIR / f"mean_surface_{hemi}_zones_rgb.vtk"
        write_vtk_rgb(out_fp, v, f, zone, scalars)
        print(f"  wrote {out_fp.name}")

    print("\nDone. Load the _zones_rgb.vtk files in Slicer:")
    print("  The default color will show the zones directly (no colormap needed).")
    print("  Toggle to zone_22q_only / zone_psychosis_only / zone_conjunction")
    print("  for individual binary masks.")


if __name__ == "__main__":
    main()
