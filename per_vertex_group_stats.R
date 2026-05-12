# Per-vertex group test on signed normal displacement and log-Jacobian.
#
# Mirrors Csernansky et al. (2005) Fig. 3: a map of mean inward/outward
# deformation in one group relative to another, with FDR-controlled
# vertex-wise significance.
#
# Inputs:
#   ../shape_features/disp_{hemi}.npy       (S x N signed normal disp, mm)
#   ../shape_features/logjac_{hemi}.npy     (S x N log per-vertex area ratio)
#   ../shape_features/sessions_{hemi}.csv   (sub, ses, file)
#   ../clinical_metadata.csv                (sub, ses, group, age, sex, ...)
#
# Outputs:
#   ../shape_features/vertex_stats_disp_{hemi}.csv
#   ../shape_features/vertex_stats_logjac_{hemi}.csv
#
# Columns: vertex, beta_group, t_group, p_group, p_fdr, mean_HC, mean_22q

suppressPackageStartupMessages({
  library(reticulate)
  library(dplyr)
})

shape_dir   <- "/Users/aaronalthauser/MRI_local/myShapeDNA/shape_features"
clinical_fp <- "/Users/aaronalthauser/MRI_local/myShapeDNA/clinical_metadata.csv"

np <- import("numpy")

# Expect metadata with columns: sub, ses, group, age, sex
clinical <- read.csv(clinical_fp, stringsAsFactors = FALSE)
stopifnot(all(c("sub", "ses", "group", "age", "sex") %in% names(clinical)))

run_vertex_stats <- function(feature_name, hemi) {
  npy_fp <- file.path(shape_dir, sprintf("%s_%s.npy", feature_name, hemi))
  ses_fp <- file.path(shape_dir, sprintf("sessions_%s.csv", hemi))
  out_fp <- file.path(shape_dir,
                      sprintf("vertex_stats_%s_%s.csv", feature_name, hemi))

  if (!file.exists(npy_fp)) {
    message(sprintf("  [%s %s] missing %s, skipping", feature_name, hemi, npy_fp))
    return(invisible(NULL))
  }

  Y    <- np$load(npy_fp)                       # (S, N)
  sess <- read.csv(ses_fp, stringsAsFactors = FALSE)
  meta <- sess %>% left_join(clinical, by = c("sub", "ses"))
  stopifnot(nrow(meta) == nrow(Y))

  # Drop rows with missing covariates
  keep <- complete.cases(meta[, c("group", "age", "sex")])
  if (any(!keep)) {
    message(sprintf("  [%s %s] dropping %d rows with missing covariates",
                    feature_name, hemi, sum(!keep)))
    Y    <- Y[keep, , drop = FALSE]
    meta <- meta[keep, , drop = FALSE]
  }

  grp <- factor(meta$group, levels = c("HC", "22q"))
  age <- meta$age
  sex <- factor(meta$sex)

  # Vectorized fit: same design matrix at every vertex, so build X once
  X <- model.matrix(~ grp + age + sex)
  col_group <- which(colnames(X) == "grp22q")
  XtX_inv <- solve(crossprod(X))                 # (p x p)
  H <- XtX_inv %*% t(X)                          # (p x S)
  df_resid <- nrow(X) - ncol(X)

  beta <- H %*% Y                                # (p x N)
  fitted <- X %*% beta                           # (S x N)
  resid  <- Y - fitted
  rss    <- colSums(resid^2)                    # (N,)
  sigma2 <- rss / df_resid
  se_b   <- sqrt(sigma2 * XtX_inv[col_group, col_group])  # (N,)
  t_b    <- beta[col_group, ] / se_b
  p_b    <- 2 * pt(-abs(t_b), df = df_resid)
  p_fdr  <- p.adjust(p_b, method = "BH")

  mask_hc  <- grp == "HC"
  mask_22q <- grp == "22q"
  mean_hc  <- colMeans(Y[mask_hc, , drop = FALSE])
  mean_22q <- colMeans(Y[mask_22q, , drop = FALSE])

  out <- data.frame(
    vertex     = seq_len(ncol(Y)),
    beta_group = beta[col_group, ],
    t_group    = t_b,
    p_group    = p_b,
    p_fdr      = p_fdr,
    mean_HC    = mean_hc,
    mean_22q   = mean_22q
  )
  write.csv(out, out_fp, row.names = FALSE)

  n_sig <- sum(p_fdr < 0.05)
  message(sprintf("  [%s %s] %d / %d vertices p_fdr<0.05, wrote %s",
                  feature_name, hemi, n_sig, ncol(Y), basename(out_fp)))
}

# Tiny %||% helper in case we're not in rlang
`%||%` <- function(a, b) if (is.null(a)) b else a

for (feat in c("disp", "logjac")) {
  for (hemi in c("lh", "rh")) {
    run_vertex_stats(feat, hemi)
  }
}
