library(dplyr)
  
vols <- read.csv("/Users/aaronalthauser/MRI_local/myMixedModelsTrajectories/all_fs_volumes_backup.csv") 
hist_df <- read.csv("/Users/aaronalthauser/MRI_local/myShapeDNA/all_claustrum_hist.csv")
evs <- read.csv("/Users/aaronalthauser/MRI_local/myShapeDNA/all_claustrum_evs.csv") 
psychose <- read.csv("/Users/aaronalthauser/MRI_local/myMixedModelsTrajectories/Psychose_lifetime_table.csv")
bins <- read.csv("/Users/aaronalthauser/MRI_local/myShapeDNA/all_claustrum_level_sets_ef1_4.csv")
iq <- read.csv("/Users/aaronalthauser/MRI_local/myMixedModelsTrajectories/demographics_claustrum_IQ.csv")

# Standard threshold: remove scans > 2 SD from mean                                                       
# vols_qc <- vols[abs(vols$euler_z) <= 1.5, ]                                                   

combined <- merge(bins, hist_df,  by = c("subject", "session"))
combined <- merge(combined, evs, by = c("subject", "session"))                                                                               
combined <- merge(combined, iq, by = c("subject", "session"))
combined <- merge(combined, vols[, c("subject", "session", "Diagnosis_bin", "Age", "measure_eTIV")], by = c("subject", "session")) 

combined <- combined[!is.na(combined$Diagnosis), ] 

  meta <- combined %>%
    mutate(                                                                                                                 
      sub   = subject,
      ses   = session,                                                                                                      
      group = case_when(
        Diagnosis == "Normal_Control" ~ "HC",                                                                               
        Diagnosis == "VCFS"           ~ "22q",
        TRUE                          ~ NA_character_
      ),
      age = Age.y,                                                                                                          
      sex = Gender_bin
    ) %>%                                                                                                                   
    filter(!is.na(group)) %>%
    dplyr::select(sub, ses, group, age, sex)

  write.csv(meta, "/Users/aaronalthauser/MRI_local/myShapeDNA/clinical_metadata.csv",                                       
            row.names = FALSE)
  table(meta$group)