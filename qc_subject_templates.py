"""
qc_subject_templates.py

QC report for the subject-template build (build_subject_templates.py).
Reads subjects_{hemi}.csv and per_session_transforms_{hemi}.csv from
shape_features/subject_templates/ and emits:

  - summary stats (overall + by group, if metadata supplied)
  - flagged_subjects.csv : subjects failing any QC threshold
  - flagged_sessions.csv : individual visits with large rigid corrections
                          (often the smoking gun for a flagged subject)

Thresholds (override on CLI):
  --min-kept-frac      vertex-keep fraction below this is suspect (default 0.50)
  --max-mean-resid-mm  template-to-visit mean residual above this is suspect (1.0)
  --max-translation-mm per-visit rigid translation magnitude above this is large (3.0)
  --max-rotation-deg   per-visit rotation magnitude above this is large (5.0)

Usage:
  python qc_subject_templates.py
  python qc_subject_templates.py --metadata ../clinical_metadata_full.csv
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
TPL_DIR = REPO / "shape_features" / "subject_templates"
HEMIS = ["lh", "rh"]


def rotation_angle_deg(R):
    """Geodesic angle of a rotation matrix (radians -> degrees)."""
    tr = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    return np.degrees(np.arccos(tr))


def load_hemi(hemi):
    s = pd.read_csv(TPL_DIR / f"subjects_{hemi}.csv")
    x = pd.read_csv(TPL_DIR / f"per_session_transforms_{hemi}.csv")
    R = x[[f"R{i}{j}" for i in range(3) for j in range(3)]].values.reshape(-1, 3, 3)
    x["trans_mm"] = np.linalg.norm(x[["tx", "ty", "tz"]].values, axis=1)
    x["rot_deg"] = [rotation_angle_deg(Rk) for Rk in R]
    return s, x


def summarize(df, cols, label):
    print(f"\n  --- {label} (n={len(df)}) ---")
    print(df[cols].describe().round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", default=None,
                    help="CSV with sub,group for group-stratified summary")
    ap.add_argument("--min-kept-frac", type=float, default=0.50)
    ap.add_argument("--max-mean-resid-mm", type=float, default=1.0)
    ap.add_argument("--max-translation-mm", type=float, default=3.0)
    ap.add_argument("--max-rotation-deg", type=float, default=5.0)
    ap.add_argument("--max-final-delta-mm", type=float, default=0.1,
                    help="Only flag did_not_converge when final_delta exceeds "
                         "this. Hitting max_iter while delta is small is "
                         "asymptotic plateau, not failure.")
    args = ap.parse_args()

    meta = None
    if args.metadata:
        meta = pd.read_csv(args.metadata).drop_duplicates("sub")[["sub", "group"]]

    flagged_subj_all = []
    flagged_sess_all = []

    for hemi in HEMIS:
        if not (TPL_DIR / f"subjects_{hemi}.csv").exists():
            print(f"=== {hemi.upper()} ===  no outputs found, skipping")
            continue

        subj, xform = load_hemi(hemi)
        subj["hemi"] = hemi
        xform["hemi"] = hemi

        n_max_iter = subj["n_iter"].max()
        # Only treat as genuine non-convergence when final_delta is also large.
        # Hitting max_iter at delta < 0.1 mm is asymptotic plateau, fine.
        subj["did_not_converge"] = ((subj["n_iter"] >= n_max_iter) &
                                    (subj["final_delta_mm"] > args.max_final_delta_mm))

        print(f"\n=== {hemi.upper()} ===")
        print(f"  {len(subj)} subjects, {len(xform)} sessions")
        summarize(subj,
                  ["n_visits", "n_iter", "final_delta_mm",
                   "mean_residual_mm", "mean_kept_frac"],
                  "subject-template stats")

        if meta is not None:
            j = subj.merge(meta, on="sub", how="left")
            for g, gdf in j.groupby("group", dropna=False):
                summarize(gdf,
                          ["n_visits", "mean_residual_mm", "mean_kept_frac"],
                          f"group={g}")

        # --- subject-level flags ---
        flags = pd.DataFrame({
            "low_kept_frac":    subj["mean_kept_frac"] < args.min_kept_frac,
            "high_residual":    subj["mean_residual_mm"] > args.max_mean_resid_mm,
            "did_not_converge": subj["did_not_converge"],
        })
        flagged_mask = flags.any(axis=1)
        flagged = subj.loc[flagged_mask].copy()
        flagged["reasons"] = flags.loc[flagged_mask].apply(
            lambda r: ",".join([c for c, v in r.items() if v]), axis=1)
        print(f"\n  flagged subjects: {len(flagged)} / {len(subj)} "
              f"({100*len(flagged)/len(subj):.1f}%)")
        if len(flagged):
            print(flagged[["sub", "n_visits", "mean_residual_mm",
                           "mean_kept_frac", "reasons"]]
                  .sort_values("mean_kept_frac").head(20).to_string(index=False))
        flagged_subj_all.append(flagged)

        # --- session-level flags (large rigid corrections) ---
        big_xf = xform[(xform["trans_mm"] > args.max_translation_mm) |
                       (xform["rot_deg"] > args.max_rotation_deg)].copy()
        print(f"  sessions with large rigid corrections: {len(big_xf)} / {len(xform)} "
              f"(>{args.max_translation_mm} mm or >{args.max_rotation_deg} deg)")
        if len(big_xf):
            print(big_xf[["sub", "ses", "trans_mm", "rot_deg"]]
                  .sort_values("trans_mm", ascending=False).head(20).to_string(index=False))
        flagged_sess_all.append(big_xf)

    # --- cross-hemi intersection ---
    if len(flagged_subj_all) == 2 and all(len(f) for f in flagged_subj_all):
        lh_flag = set(flagged_subj_all[0]["sub"])
        rh_flag = set(flagged_subj_all[1]["sub"])
        both = sorted(lh_flag & rh_flag)
        print(f"\n=== CROSS-HEMI ===")
        print(f"  flagged in LH only: {len(lh_flag - rh_flag)}")
        print(f"  flagged in RH only: {len(rh_flag - lh_flag)}")
        print(f"  flagged in BOTH:    {len(both)}    <-- highest priority for review")
        if both:
            print("  " + ", ".join(both[:30]) + (" ..." if len(both) > 30 else ""))

    if flagged_subj_all:
        out = pd.concat(flagged_subj_all, ignore_index=True)
        out.to_csv(TPL_DIR / "flagged_subjects.csv", index=False)
        print(f"\n  wrote {TPL_DIR / 'flagged_subjects.csv'}  ({len(out)} rows)")
    if flagged_sess_all:
        out = pd.concat(flagged_sess_all, ignore_index=True)
        out.to_csv(TPL_DIR / "flagged_sessions.csv", index=False)
        print(f"  wrote {TPL_DIR / 'flagged_sessions.csv'}  ({len(out)} rows)")


if __name__ == "__main__":
    main()
