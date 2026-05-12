"""
Csernansky Fig. 3-style deformation maps for within-22q psychosis contrasts.

For each psychosis outcome with FDR survivors, writes a colored VTK with:
  disp_mm             signed displacement (psychosis=1 minus psychosis=0), mm
  disp_mm_clipped     clipped +-0.75 mm
  disp_t              t-statistic
  disp_t_fdr          t-stat, non-significant vertices zeroed
  disp_neglog10p      -log10(p_fdr)

Also writes an "overlap" VTK per hemisphere showing which psychosis
outcomes have FDR-significant vertices at each location, so you can
compare the psychosis pattern to the HC vs 22q pattern.

Inputs:
  ../shape_features/mean_surface_{hemi}.vtk
  ../shape_features/psychosis/vertex_stats_{feat}_{hemi}_{outcome}.csv
  ../shape_features/vertex_stats_disp_{hemi}.csv  (HC vs 22q, for overlay)

Outputs:
  ../shape_features/psychosis/mean_surface_{hemi}_{outcome}_colored.vtk
  ../shape_features/psychosis/mean_surface_{hemi}_overlap.vtk
"""

from pathlib import Path
import numpy as np
import pandas as pd

REPO       = Path(__file__).resolve().parent.parent.parent
SHAPE_DIR  = REPO / "shape_features"
PSYCH_DIR  = SHAPE_DIR / "psychosis"
HEMIS      = ["lh", "rh"]

# Focus on outcomes that had FDR survivors
OUTCOMES_DISP = [
    "SCI_DI_Psychose_lifetime",
    "schizo_or_psychose",
    "schizo_or_psychose_or_schizoaff",
]
# Also generate for all outcomes (logjac had some FDR survivors too)
ALL_OUTCOMES = [
    "SIPS_group_stable_1_prog_0",
    "SCI_DI_Psychose_lifetime",
    "schizo_or_psychose",
    "schizo_or_psychose_or_schizoaff",
    "PPS_pos_neg",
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
        fh.write("claustrum psychosis vertex stats\n")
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
        print(f"  mesh: {n_vert} vertices, {f.shape[0]} faces")

        # --- Per-outcome colored VTKs ---
        overlap_fdr = {}  # outcome -> bool mask of FDR<0.05

        for outcome in ALL_OUTCOMES:
            for feat in ["disp", "logjac"]:
                csv_fp = PSYCH_DIR / f"vertex_stats_{feat}_{hemi}_{outcome}.csv"
                if not csv_fp.exists():
                    continue

                d = pd.read_csv(csv_fp)
                diff = (d["mean_1"] - d["mean_0"]).to_numpy()
                t = d["t_stat"].to_numpy()
                pfdr = d["p_fdr"].to_numpy()
                sig = pfdr < 0.05
                n_sig = sig.sum()

                scalars = [
                    (f"{feat}_mm", diff),
                    (f"{feat}_mm_clipped", np.clip(diff, -0.75, 0.75)),
                    (f"{feat}_t", t),
                    (f"{feat}_t_fdr", np.where(sig, t, 0.0)),
                    (f"{feat}_neglog10p", -np.log10(np.clip(pfdr, 1e-20, 1.0))),
                ]

                out_fp = PSYCH_DIR / f"mean_surface_{hemi}_{feat}_{outcome}_colored.vtk"
                write_vtk_scalars(out_fp, v, f, scalars)
                print(f"    {feat} {outcome}: {n_sig} FDR<0.05")

                # track disp FDR masks for overlap
                if feat == "disp":
                    key = outcome
                    overlap_fdr[key] = sig

        # --- Overlap VTK: which psychosis definitions hit which vertices? ---
        if overlap_fdr:
            overlap_scalars = []

            # Individual FDR masks as 0/1
            for outcome, mask in overlap_fdr.items():
                short = outcome.replace("SCI_DI_", "").replace("_lifetime", "")
                overlap_scalars.append(
                    (f"fdr_{short}", mask.astype(np.float32))
                )

            # Count: how many outcomes are FDR-significant at each vertex
            all_masks = np.stack(list(overlap_fdr.values()), axis=0)
            count = all_masks.sum(axis=0).astype(np.float32)
            overlap_scalars.append(("fdr_outcome_count", count))

            # HC vs 22q overlay if available
            hc_fp = SHAPE_DIR / f"vertex_stats_disp_{hemi}.csv"
            if hc_fp.exists():
                hc = pd.read_csv(hc_fp)
                hc_sig = (hc["p_fdr"].to_numpy() < 0.05).astype(np.float32)
                hc_t = hc["t_group"].to_numpy()
                overlap_scalars.append(("hc_vs_22q_fdr", hc_sig))
                overlap_scalars.append(("hc_vs_22q_t", hc_t))

                # Conjunction: vertices significant in BOTH HC-vs-22q AND
                # at least one psychosis outcome
                conjunction = ((hc_sig > 0) & (count > 0)).astype(np.float32)
                overlap_scalars.append(("conjunction_hc_psychosis", conjunction))
                n_conj = int(conjunction.sum())
                n_hc = int(hc_sig.sum())
                n_any_psych = int((count > 0).sum())
                print(f"\n  Overlap summary ({hemi.upper()}):")
                print(f"    HC vs 22q FDR<0.05:         {n_hc}")
                print(f"    Any psychosis FDR<0.05:     {n_any_psych}")
                print(f"    Conjunction (both):         {n_conj}")
                if n_any_psych > 0 and n_hc > 0:
                    pct = 100 * n_conj / n_any_psych
                    print(f"    % psychosis vertices in HC-vs-22q: {pct:.1f}%")

            overlap_fp = PSYCH_DIR / f"mean_surface_{hemi}_overlap.vtk"
            write_vtk_scalars(overlap_fp, v, f, overlap_scalars)

    print("\nDone. Open in FSLeyes / ParaView:")
    print("  - *_colored.vtk: per-outcome t-maps (use disp_t_fdr scalar)")
    print("  - *_overlap.vtk: conjunction with HC-vs-22q pattern")


if __name__ == "__main__":
    main()
