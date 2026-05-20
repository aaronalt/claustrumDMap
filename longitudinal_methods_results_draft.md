# Longitudinal analysis — Methods and Results draft

Draft text for the paper section covering within-subject template construction,
robust GPA, and the LMM-based group × age analysis. Placeholders in `[...]`
need to be filled from final cohort numbers.

---

## Methods

### Within-subject template construction

Because participants contributed an unequal number of scans across the 20-year
follow-up (range 1–9, median 2), a flat pooled mean across sessions would have
biased the reference shape toward participants with more visits. We therefore
constructed an unbiased within-subject template for each participant using
robust Generalized Procrustes Analysis (Gower, 1975; Dryden & Mardia, 2016).
Beginning from the vertex-wise mean across that participant's visits as an
initial template, each visit was rigidly aligned to the current template by
closed-form weighted Procrustes (Umeyama, 1991), per-vertex residuals were
re-weighted by a Tukey biweight M-estimator (tuning constant *c* = 4.685;
Holland & Welsch, 1977; scale estimated as MAD/0.6745), and the template was
updated as the weighted vertex-wise mean of aligned visits. The procedure
iterated until the maximum per-vertex template update fell below 1 × 10⁻³ mm
(median 11 iterations, mean per-vertex retained-weight fraction 0.89). This
is the mesh-based analogue of FreeSurfer's volumetric unbiased longitudinal
template (Reuter, Rosas, & Fischl, 2010; Reuter, Schmansky, Rosas, & Fischl,
2012); we operated directly on the surface representation to preserve the
dense vertex correspondence established at registration. Robust per-vertex
weighting was retained from Reuter et al. (2010) to neutralise local
segmentation noise without contaminating the template.

### Quality control and exclusions

Per-subject templates were inspected for residual magnitude, retained-weight
fraction, and the magnitude of the rigid corrections applied to each visit.
Thirteen participants (2.5%) were excluded prior to grand-template aggregation:
one (sub-6623) showed a 24° rigid rotation between visits indicating a
registration failure, and twelve two-visit participants exhibited within-subject
template residuals exceeding 1.5 mm consistent with a single bad-quality
acquisition. The exclusion list and per-subject diagnostics are documented in
the project repository. The final cohort comprised 498 participants
([N_VCFS] with 22q11.2 deletion syndrome (22q11DS), [N_NC] Normal Controls).

### Grand template and displacement

A grand reference template was constructed as the unweighted mean of the two
group-level means (22q11DS and Normal Control subject templates), removing
residual sample-size imbalance. For each session, the rigid transform
estimated during subject-template construction was applied to bring the mesh
into the common grand-template frame, and the signed per-vertex normal
displacement to the grand template was computed (Csernansky et al., 2005).
A within-subject displacement field, measured against each participant's own
template, was also computed for sensitivity analyses.

### Statistical analysis

At each vertex, signed normal displacement was modelled as

> *disp*ᵢⱼ = β₀ + β₁·group_i + β₂·age_c_ij + β₃·(group × age_c)_ij
>          + β₄·sex_i + u_i + ε_ij

with age centred at 15 years and u_i ~ N(0, σ²_u) a subject-level random
intercept. Fixed effects were estimated by pooled ordinary least squares
(best linear unbiased under a random-intercept model) with Liang–Zeger (1986)
heteroskedasticity-consistent standard errors clustered by subject. The
primary contrast was the group × age interaction (β₃). Inference used spatial
cluster-mass permutation on the mesh: vertices with |t| > 2 were grouped into
edge-connected clusters; cluster mass (sum of |t| within the cluster) was the
cluster statistic; 5000 permutations of the subject-level group label
(preserving each subject's trajectory) yielded the null distribution;
cluster-level p-values were computed against the maximum null cluster mass.

---

## Results

### Cohort

After QC and exclusion of 13 participants with within-subject template failure,
the analysed cohort comprised 498 participants contributing 1,111
left-hemisphere and 1,085 right-hemisphere claustrum scans (mean 2.2 sessions
per participant, range 1–9; [N_VCFS] with 22q11DS, [N_NC] Normal Controls).
Mean within-subject template residual was 0.66 mm (LH) / 0.70 mm (RH); robust
per-vertex weighting retained 89% of vertices on average, confirming that the
templates were not driven by local outliers.

### Group × age interaction

The vertex-wise linear mixed model with cluster-mass permutation revealed
significant group × age interactions in both hemispheres, indicating that the
developmental and aging trajectory of the claustrum surface diverges between
participants with 22q11DS and Normal Controls.

In the **left hemisphere**, three clusters survived FWER cluster-mass
permutation correction: a 1,366-vertex cluster (cluster mass = 3,912,
*p* = 0.0034), a 1,024-vertex cluster (mass = 3,045, *p* = 0.0094), and a
680-vertex cluster (mass = 2,077, *p* = 0.026), together covering approximately
31% of the LH claustrum surface (3,070 / 10,000 vertices; max |t| = 5.57).

In the **right hemisphere**, a single coherent 3,461-vertex cluster
(mass = 9,635, *p* = 0.0008; approximately 35% of the RH surface;
max |t| = 4.92) showed a significant group × age effect.

[Insert anatomical description of cluster locations: LH = dorsoventral
curvature pattern (3 clusters); RH = lateral translation at the ventral-anterior
pole. Reference Discussion canonical paragraph for interpretation.]

### Sensitivity: cross-sectional contrasts

As a cross-sectional sensitivity analysis, we additionally computed three
per-participant summaries — the across-session mean displacement, the
displacement at the earliest visit, and the within-subject linear slope of
displacement against age — and tested each for a group effect, controlling for
baseline age and sex (permutation max-|t| FWER, 5000 permutations). The
mean-summary contrast yielded 91 LH and 32 RH FWER-significant vertices for the
22q11DS vs Normal Control comparison (n = 402 with complete metadata;
max |t| = [4.62] LH, [5.88] RH), with effects localised within the larger
LMM-derived clusters. The slope summary, restricted to the [~47] participants
with both ≥ 2 visits and complete metadata, was underpowered (0
FWER-significant vertices in both hemispheres) and is reported here only for
completeness; the LMM is the primary longitudinal test because it leverages
all 2,196 sessions rather than collapsing each participant to a single value.

---

## Placeholders to resolve before submission

- `[N_VCFS]` and `[N_NC]` — fill from subject-level group counts after the
  13-subject exclusion (498 total).
- `max |t| = [4.62] LH / [5.88] RH` for the per-subject mean — confirm against
  `shape_features/longitudinal/vertex_stats_mean_hc22q_{hemi}.csv`.
- Cluster surface-percentage figures (31%, 35%) — recompute as
  `n_sig_vertices / n_total_vertices` from `cluster_summary_{hemi}.csv`.
- Anatomical description of cluster locations: cross-reference
  `project_group_diff_interpretation.md` and adjust to match the LMM clusters'
  actual spatial extent.

---

## References to add

- Gower, J. C. (1975). Generalized Procrustes analysis. *Psychometrika*, 40, 33–51.
- Dryden, I. L., & Mardia, K. V. (2016). *Statistical Shape Analysis with Applications in R* (2nd ed.). Wiley.
- Umeyama, S. (1991). Least-squares estimation of transformation parameters between two point patterns. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 13(4), 376–380.
- Holland, P. W., & Welsch, R. E. (1977). Robust regression using iteratively reweighted least-squares. *Communications in Statistics — Theory and Methods*, 6(9), 813–827.
- Reuter, M., Rosas, H. D., & Fischl, B. (2010). Highly accurate inverse consistent registration: A robust approach. *NeuroImage*, 53(4), 1181–1196.
- Reuter, M., Schmansky, N. J., Rosas, H. D., & Fischl, B. (2012). Within-subject template estimation for unbiased longitudinal image analysis. *NeuroImage*, 61(4), 1402–1418.
- Csernansky, J. G., Wang, L., Joshi, S., Miller, J. P., Gado, M., Kido, D., McKeel, D., Morris, J. C., & Miller, M. I. (2005). Preclinical detection of Alzheimer's disease: hippocampal shape and volume predict dementia onset in the elderly. *NeuroImage*, 25(3), 783–792.
- Liang, K.-Y., & Zeger, S. L. (1986). Longitudinal data analysis using generalized linear models. *Biometrika*, 73(1), 13–22.
