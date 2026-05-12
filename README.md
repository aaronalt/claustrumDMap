# Csernansky et al. (2005) analog for claustrum morphometry

Per-vertex signed normal displacement and log-Jacobian analysis mirroring:

> Csernansky, J.G. et al. (2005). *Preclinical detection of Alzheimer's
> disease: hippocampal shape and volume predict dementia onset in the
> elderly.* NeuroImage 25:783–792.

## Run order

1. **Registration** (existing script, must be run first):
   ```
   python ../../register_meshes_remesh.py
   ```
   Produces `../../spharm_input_registered/` with every subject sharing the
   template triangulation via ICP + nearest-neighbor pullback.

2. **Per-vertex features**:
   ```
   python compute_displacement_jacobian.py
   ```
   Writes `../../shape_features/`:
   - `mean_surface_{lh,rh}.vtk`
   - `disp_{lh,rh}.npy`            signed normal displacement, mm
   - `logjac_{lh,rh}.npy`          log per-vertex lumped area ratio
   - `sessions_{lh,rh}.csv`

   If HC:22q is imbalanced by more than ~2:1, rerun with a group-balanced
   reference mean (requires metadata with `sub,ses,group`):
   ```
   python compute_displacement_jacobian.py \
       --mean-mode balanced \
       --metadata ../../clinical_metadata.csv
   ```

3. **Group statistics**:
   ```
   Rscript per_vertex_group_stats.R
   ```
   Writes `../../shape_features/vertex_stats_{disp,logjac}_{lh,rh}.csv`.
   Requires `../../clinical_metadata.csv` with columns `sub, ses, group, age,
   sex`, where `group` uses levels `HC` and `22q`.

4. **Visualization** (Csernansky Fig. 3-style colored VTK):
   ```
   python visualize_vertex_stats.py
   ```
   Writes `../../shape_features/mean_surface_{lh,rh}_colored.vtk`. Open in
   ParaView / 3D Slicer, color by `disp_mm_clipped_075` with the RdBu_r
   colormap clamped at +/- 0.75 mm to match the reference paper.

5. **Spectral correspondence QC** (optional):
   ```
   python spectral_correspondence_qc.py
   ```
   Compares the geometric (ICP+NN) correspondence to a k=2 spectral-NN
   correspondence and flags vertices where they disagree persistently.
   Use the resulting mask to gray out QC-suspect regions on the figures.

## Method notes

- **Correspondence**: geometric (ICP + NN to template triangulation). A
  pure spectral correspondence via LaPy eigenfunctions is *not* used for
  the claustrum because EF3+ rotate relative to anatomy across subjects
  (see `../../ef_analysis_summary.md`, 2026-04-08). EF1 and EF2 alone are
  insufficient to localize a point on this thin sheet. Spectral matching
  is provided as a QC tool only.

- **Reference surface**: arithmetic mean of all subjects (pooled). This
  is equivalent to separate HC / 22q templates for log-Jacobian statistics
  (the group coefficient is invariant to an additive per-vertex constant)
  and differs only at second order for signed displacement (normal-
  direction changes). Use `--mean-mode balanced` for imbalanced groups.

- **Signed normal displacement**: `disp_s[i] = (V_s[i] - mean_v[i]) .
  n(mean_v)[i]`. Negative = inward, positive = outward, units = mm.
  Exactly the Csernansky definition.

- **Log-Jacobian**: per-vertex lumped area from LaPy's `Solver(mesh,
  lump=True).mass` diagonal = (1/3) * sum of incident triangle areas.
  `logjac_s[i] = log(a_s[i] / a_mean[i])`. This is the discrete analog
  of the Jacobian determinant of the deformation from mean to subject
  and is better behaved for statistics than area ratios.

- **Per-vertex group test**: `lm(y ~ group + age + sex)` at each vertex,
  vectorized via a shared design matrix, with Benjamini-Hochberg FDR
  correction.
