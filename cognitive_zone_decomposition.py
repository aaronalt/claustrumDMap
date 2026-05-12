"""
Zone decomposition for cognitive-shape overlap, analogous to psychosis zones.

For each IQ measure (VIQ, FSIQ) within 22q:
  Zone 0 = neither (gray)
  Zone 1 = HC-vs-22q only (blue)       — group shape difference
  Zone 2 = IQ-shape only (red)         — cognition-specific
  Zone 3 = conjunction (yellow)         — overlapping

Also builds a combined IQ overlap:
  Vertices significant for BOTH VIQ and FSIQ within 22q.

Reads sig masks from vertex_stats CSVs produced by vertex_tests_cluster_perm.py
and vertex_tests_cognitive.py.

Outputs:
  mean_surface_{hemi}_zones_cog_{measure}.vtk    — zone VTKs
  mean_surface_{hemi}_zones_cog_{measure}_rgb.vtk — baked RGB
  mean_surface_{hemi}_cog_overlap.vtk             — multi-measure overlap
"""

from pathlib import Path
import numpy as np
import pandas as pd

REPO      = Path(__file__).resolve().parent.parent.parent
SHAPE_DIR = REPO / "shape_features"
CLUST_DIR = SHAPE_DIR / "cluster_perm"
COG_DIR   = SHAPE_DIR / "cognitive"
HEMIS     = ["lh", "rh"]

ZONE_COLORS = {
    0: (0.65, 0.65, 0.65),   # gray — neither
    1: (0.20, 0.40, 0.90),   # blue — HC-vs-22q only
    2: (0.90, 0.20, 0.20),   # red  — IQ only
    3: (1.00, 0.85, 0.10),   # yellow — conjunction
}

COG_MEASURES = ["VIQ_SC", "FSIQ_SC", "exec_DigitSpRA", "exec_CPT_Dval"]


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
        fh.write("claustrum cognitive zone decomposition\n")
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


def write_vtk_rgb(path, v, f, zone, extra_scalars):
    n_pts = v.shape[0]
    n_poly = f.shape[0]
    with open(path, "w") as fh:
        fh.write("# vtk DataFile Version 2.0\n")
        fh.write("claustrum cognitive zone RGB\n")
        fh.write("ASCII\n")
        fh.write("DATASET POLYDATA\n")
        fh.write(f"POINTS {n_pts} float\n")
        for p in v:
            fh.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
        fh.write(f"POLYGONS {n_poly} {n_poly * 4}\n")
        for t in f:
            fh.write(f"3 {t[0]} {t[1]} {t[2]}\n")
        fh.write(f"\nPOINT_DATA {n_pts}\n")

        # Baked RGB
        fh.write("COLOR_SCALARS zone_rgb 3\n")
        for z in zone:
            r, g, b = ZONE_COLORS[int(z)]
            fh.write(f"{r:.3f} {g:.3f} {b:.3f}\n")

        # Zone as integer
        fh.write("SCALARS zone float 1\n")
        fh.write("LOOKUP_TABLE default\n")
        for z in zone:
            fh.write(f"{float(z):.0f}\n")

        # Individual zone masks
        zone_names = {1: "hc22q_only", 2: "iq_only", 3: "conjunction"}
        for z_val, z_name in zone_names.items():
            fh.write(f"SCALARS zone_{z_name} float 1\n")
            fh.write("LOOKUP_TABLE default\n")
            for z in zone:
                fh.write(f"{1.0 if int(z) == z_val else 0.0}\n")

        # Extra scalars
        for name, arr in extra_scalars.items():
            fh.write(f"SCALARS {name} float 1\n")
            fh.write("LOOKUP_TABLE default\n")
            for x in arr:
                fh.write(f"{float(x):.6g}\n")


def load_sig_mask(csv_path, n_vert):
    """Load sig_cluster_cft01 from a vertex_stats CSV."""
    if not csv_path.exists():
        print(f"  WARNING: {csv_path.name} not found")
        return None
    df = pd.read_csv(csv_path)
    return df["sig_cluster_cft01"].to_numpy().astype(bool)


def main():
    COG_DIR.mkdir(exist_ok=True, parents=True)

    for hemi in HEMIS:
        print(f"\n{'='*60}")
        print(f"  {hemi.upper()}")
        print(f"{'='*60}")

        mesh_fp = SHAPE_DIR / f"mean_surface_{hemi}.vtk"
        v, f = read_vtk_polydata(mesh_fp)
        n_vert = v.shape[0]

        # Load HC-vs-22q sig mask from cluster_perm results
        hc_csv = CLUST_DIR / f"vertex_stats_first_hc22q_{hemi}.csv"
        sig_hc = load_sig_mask(hc_csv, n_vert)
        if sig_hc is None:
            continue

        # Load t-maps
        hc_df = pd.read_csv(hc_csv)
        t_hc = hc_df["t_stat"].to_numpy()

        # Per-measure zone decomposition
        cog_sigs = {}
        cog_ts = {}
        for measure in COG_MEASURES:
            cog_csv = COG_DIR / f"vertex_stats_{measure}_22q_{hemi}.csv"
            sig_cog = load_sig_mask(cog_csv, n_vert)
            if sig_cog is None:
                continue
            cog_sigs[measure] = sig_cog

            cog_df = pd.read_csv(cog_csv)
            cog_ts[measure] = cog_df["t_stat"].to_numpy()

            # Zone map
            zone = np.zeros(n_vert, dtype=np.float32)
            zone[sig_hc & ~sig_cog] = 1.0   # HC-vs-22q only
            zone[~sig_hc & sig_cog] = 2.0   # IQ only
            zone[sig_hc & sig_cog]  = 3.0   # conjunction

            n0 = int((zone == 0).sum())
            n1 = int((zone == 1).sum())
            n2 = int((zone == 2).sum())
            n3 = int((zone == 3).sum())

            print(f"\n  {measure} zone decomposition:")
            print(f"    Zone 0 (neither):        {n0} ({100*n0/n_vert:.1f}%)")
            print(f"    Zone 1 (HC-vs-22q only): {n1} ({100*n1/n_vert:.1f}%)")
            print(f"    Zone 2 ({measure} only): {n2} ({100*n2/n_vert:.1f}%)")
            print(f"    Zone 3 (conjunction):    {n3} ({100*n3/n_vert:.1f}%)")

            # Write zone VTK with scalars
            extra = {
                "t_hc22q": t_hc.astype(np.float32),
                f"t_{measure}": cog_ts[measure].astype(np.float32),
            }
            write_vtk_scalars(
                COG_DIR / f"mean_surface_{hemi}_zones_cog_{measure}.vtk",
                v, f, [("zone", zone),
                       ("t_hc22q", t_hc.astype(np.float32)),
                       (f"t_{measure}", cog_ts[measure].astype(np.float32))])

            # Write RGB version
            write_vtk_rgb(
                COG_DIR / f"mean_surface_{hemi}_zones_cog_{measure}_rgb.vtk",
                v, f, zone, extra)

        # ── Multi-measure overlap VTK ──
        if len(cog_sigs) >= 2:
            # Count how many IQ measures each vertex is significant for
            iq_count = np.zeros(n_vert, dtype=np.float32)
            for measure, sig in cog_sigs.items():
                iq_count += sig.astype(np.float32)

            # Also include psychosis sig if available
            psych_csv = CLUST_DIR / f"vertex_stats_first_schizo_or_psychose_{hemi}.csv"
            sig_psych = load_sig_mask(psych_csv, n_vert)

            scalars = [
                ("sig_hc22q", sig_hc.astype(np.float32)),
            ]
            for measure in COG_MEASURES:
                if measure in cog_sigs:
                    scalars.append((f"sig_{measure}_22q",
                                    cog_sigs[measure].astype(np.float32)))
                    scalars.append((f"t_{measure}_22q",
                                    cog_ts[measure].astype(np.float32)))
            scalars.append(("iq_sig_count", iq_count))
            scalars.append(("t_hc22q", t_hc.astype(np.float32)))

            if sig_psych is not None:
                scalars.append(("sig_psychosis", sig_psych.astype(np.float32)))
                psych_df = pd.read_csv(psych_csv)
                scalars.append(("t_psychosis",
                                psych_df["t_stat"].to_numpy().astype(np.float32)))

                # Grand overlap: how many of [hc22q, VIQ, FSIQ, psychosis]
                grand_count = (sig_hc.astype(np.float32) +
                               iq_count +
                               sig_psych.astype(np.float32))
                scalars.append(("total_sig_count", grand_count))

            write_vtk_scalars(
                COG_DIR / f"mean_surface_{hemi}_cog_overlap.vtk",
                v, f, scalars)

            print(f"\n  Multi-measure overlap:")
            any_iq = iq_count > 0
            both_iq = iq_count >= 2
            print(f"    Any IQ sig: {int(any_iq.sum())} vertices")
            print(f"    Both VIQ+FSIQ: {int(both_iq.sum())} vertices")
            print(f"    HC-vs-22q & any IQ: {int((sig_hc & any_iq).sum())}")
            if sig_psych is not None:
                print(f"    Psychosis & any IQ: "
                      f"{int((sig_psych & any_iq).sum())}")
                print(f"    All three (HC, IQ, psychosis): "
                      f"{int((sig_hc & any_iq & sig_psych).sum())}")

    print(f"\n{'='*60}")
    print(f"Done. Zone VTKs in {COG_DIR}/")
    print(f"RGB files have baked colors — open directly in Slicer.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
