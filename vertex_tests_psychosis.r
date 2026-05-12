# Within-22q vertex-wise tests: do displacement/log-Jacobian patterns
  # predict psychosis subgroups?                                                                                            
  #                                                                                                                         
  # Same vectorized OLS as per_vertex_group_stats.R but:                                                                    
  #   - subset to 22q (VCFS) subjects only                                                                                  
  #   - test each psychosis outcome as the grouping variable                                                                
  #   - join via ef_histograms_with_psychose.csv (which has sub/session IDs + outcomes)                                     
                                                                                                                            
  suppressPackageStartupMessages({                                                                                          
    library(reticulate)                                                                                                     
    library(dplyr)                                                                                                          
  })
                                                                                                                            
  shape_dir   <- "/Users/aaronalthauser/MRI_local/myShapeDNA/shape_features"                                                
  clinical_fp <- "/Users/aaronalthauser/MRI_local/myShapeDNA/clinical_metadata.csv"
  psychose_fp <- "/Users/aaronalthauser/MRI_local/myShapeDNA/ef_histograms_with_psychose.csv"                               
  out_dir     <- "/Users/aaronalthauser/MRI_local/myShapeDNA/shape_features/psychosis"                                      
  dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)                                                               
                                                                                                                            
  np <- import("numpy")                                                                                                     
                  
  clinical <- read.csv(clinical_fp, stringsAsFactors = FALSE)                                                               
   
  # psychosis file has subject, session, and binary outcome columns                                                         
  psychose_raw <- read.csv(psychose_fp, stringsAsFactors = FALSE)
  outcome_cols <- c("SIPS_group_stable_1_prog_0",                                                                           
                    "SCI_DI_Psychose_lifetime",                                                                             
                    "schizo_or_psychose",                                                                                   
                    "schizo_or_psychose_or_schizoaff",                                                                      
                    "PPS_pos_neg")
  psychose <- psychose_raw %>%
    dplyr::select(subject, session, all_of(outcome_cols)) %>%
    rename(sub = subject, ses = session)
                                                                                                                            
  run_psychosis_vertex_stats <- function(feature_name, hemi, outcome_col) {                                                 
    npy_fp <- file.path(shape_dir, sprintf("%s_%s.npy", feature_name, hemi))
    ses_fp <- file.path(shape_dir, sprintf("sessions_%s.csv", hemi))                                                        
                                                                                                                            
    if (!file.exists(npy_fp)) return(invisible(NULL))                                                                       
                                                                                                                            
    Y    <- np$load(npy_fp)                                                                                                 
    sess <- read.csv(ses_fp, stringsAsFactors = FALSE)
                                                                                                                            
    # Join clinical for age/sex, then psychosis outcomes                                                                    
    meta <- sess %>%
      left_join(clinical, by = c("sub", "ses")) %>%                                                                         
      left_join(psychose, by = c("sub", "ses"))
                                                                                                                            
    # Subset to 22q only                                                                                                    
    meta$is_22q <- meta$group == "22q"
    idx_22q <- which(meta$is_22q)                                                                                           
    if (length(idx_22q) < 20) {
      message(sprintf("  [%s %s %s] only %d 22q subjects, skipping",                                                        
                      feature_name, hemi, outcome_col, length(idx_22q)))                                                    
      return(invisible(NULL))                                                                                               
    }                                                                                                                       
                  
    Y_22q    <- Y[idx_22q, , drop = FALSE]                                                                                  
    meta_22q <- meta[idx_22q, ]
                                                                                                                            
    # Drop rows missing this outcome or covariates                                                                          
    keep <- complete.cases(meta_22q[, c(outcome_col, "age", "sex")])
    if (sum(keep) < 20) {                                                                                                   
      message(sprintf("  [%s %s %s] only %d complete cases, skipping",
                      feature_name, hemi, outcome_col, sum(keep)))                                                          
      return(invisible(NULL))                                                                                               
    }
    Y_22q    <- Y_22q[keep, , drop = FALSE]                                                                                 
    meta_22q <- meta_22q[keep, ]                                                                                            
   
    outcome <- factor(meta_22q[[outcome_col]], levels = c(0, 1))                                                            
    n0 <- sum(outcome == "0")
    n1 <- sum(outcome == "1")                                                                                               
    if (n0 < 5 || n1 < 5) {                                                                                                 
      message(sprintf("  [%s %s %s] group sizes %d/%d too small, skipping",
                      feature_name, hemi, outcome_col, n0, n1))                                                             
      return(invisible(NULL))
    }                                                                                                                       
                  
    age <- meta_22q$age
    sex <- factor(meta_22q$sex)
                                                                                                                            
    X <- model.matrix(~ outcome + age + sex)
    col_out <- which(colnames(X) == "outcome1")                                                                             
    XtX_inv <- solve(crossprod(X))                                                                                          
    H <- XtX_inv %*% t(X)                                                                                                   
    df_resid <- nrow(X) - ncol(X)                                                                                           
                                                                                                                            
    beta <- H %*% Y_22q
    fitted <- X %*% beta                                                                                                    
    resid  <- Y_22q - fitted
    rss    <- colSums(resid^2)
    sigma2 <- rss / df_resid                                                                                                
    se_b   <- sqrt(sigma2 * XtX_inv[col_out, col_out])
    t_b    <- beta[col_out, ] / se_b                                                                                        
    p_b    <- 2 * pt(-abs(t_b), df = df_resid)                                                                              
    p_fdr  <- p.adjust(p_b, method = "BH")                                                                                  
                                                                                                                            
    mask_0 <- outcome == "0"                                                                                                
    mask_1 <- outcome == "1"
                                                                                                                            
    result <- data.frame(
      vertex   = seq_len(ncol(Y_22q)),
      beta     = beta[col_out, ],                                                                                           
      t_stat   = t_b,
      p_raw    = p_b,                                                                                                       
      p_fdr    = p_fdr,
      mean_0   = colMeans(Y_22q[mask_0, , drop = FALSE]),
      mean_1   = colMeans(Y_22q[mask_1, , drop = FALSE])                                                                    
    )
                                                                                                                            
    out_fp <- file.path(out_dir,
      sprintf("vertex_stats_%s_%s_%s.csv", feature_name, hemi, outcome_col))                                                
    write.csv(result, out_fp, row.names = FALSE)                                                                            
   
    n_sig   <- sum(p_fdr < 0.05)                                                                                            
    n_nom   <- sum(p_b < 0.05)
    min_p   <- min(p_b)                                                                                                     
    message(sprintf("  [%s %s %s] n=%d (%d/%d), nom p<0.05: %d, FDR<0.05: %d, min p=%.2e",
                    feature_name, hemi, outcome_col,                                                                        
                    nrow(Y_22q), n0, n1, n_nom, n_sig, min_p))
  }                                                                                                                         
                  
  # --- Run all combinations ---                                                                                            
  message("=== Within-22q psychosis validation ===\n")
  for (oc in outcome_cols) {                                                                                                
    message(sprintf("\n--- %s ---", oc))
    for (feat in c("disp", "logjac")) {                                                                                     
      for (hemi in c("lh", "rh")) {
        run_psychosis_vertex_stats(feat, hemi, oc)                                                                          
      }                                                                                                                     
    }
  }                                                                                                                         
  message("\nDone. Results in: ", out_dir)