#!/usr/bin/env Rscript
################################################################################
# Age_Continuous_Ephys_Stats.R
# Continuous Age LME Regression & ANCOVA (Mouse Age in Weeks vs Ephys Properties)
#
# MODEL (single value per cell):
#   Full interaction LME: response ~ Age_Weeks * Genotype + (1 | Animal)
#   Within-genotype LME:  response ~ Age_Weeks + (1 | Animal)
#   If Age_Weeks:Genotype p < 0.05 -> emtrends pairwise slope comparison.
#
# OUTPUT:
#   - paper_data/Age_Continuous_R_Stats_Results.csv
################################################################################

source(if (file.exists("R_scripts/lme_helpers.R")) "R_scripts/lme_helpers.R" else "lme_helpers.R")

cat("\n==============================================================================\n")
cat("CONTINUOUS AGE LME REGRESSION & ANCOVA STATISTICAL ANALYSIS (R / lmerTest)\n")
cat("==============================================================================\n\n")

base_dir <- get_data_root()
mdf <- read.csv(get_master_df_path(), stringsAsFactors = FALSE)
mdf$Cell_ID <- trimws(as.character(mdf$Cell_ID))
mdf$Age_Weeks <- suppressWarnings(as.numeric(mdf$Mouse.Age..weeks.))

mdf_map <- mdf[, c("Cell_ID", "Age_Weeks")]
mdf_map <- mdf_map[!duplicated(mdf_map$Cell_ID), ]

results_list <- list()

record_continuous_stats <- function(fig_label, subpanel, metric_name, pathway, condition, df_sub, val_col) {
  df_sub$Cell_ID  <- trimws(as.character(df_sub$Cell_ID))
  df_sub$Genotype <- ifelse(std_genotype(df_sub$Genotype) == "GNB1", "I80T/+", std_genotype(df_sub$Genotype))

  if (!"Age_Weeks" %in% colnames(df_sub)) {
    df_sub <- merge(df_sub, mdf_map, by = "Cell_ID", all.x = TRUE)
  }
  df_sub$Animal <- derive_animal(df_sub$Cell_ID)

  clean <- df_sub[!is.na(df_sub$Age_Weeks) & !is.na(df_sub[[val_col]]) & df_sub$Genotype %in% c("WT", "I80T/+"), ]
  if (nrow(clean) < 8) return(NULL)

  clean$Genotype <- factor(clean$Genotype, levels = c("WT", "I80T/+"))
  clean$Animal   <- factor(clean$Animal)
  clean$Y        <- as.numeric(clean[[val_col]])

  # Per-genotype LME slopes: Y ~ Age_Weeks + (1 | Animal)
  fit_geno_lme <- function(sub_d) {
    fit <- tryCatch(suppressMessages(lmer(Y ~ Age_Weeks + (1 | Animal), data = sub_d, REML = TRUE)), error = function(e) NULL)
    lm_r2 <- tryCatch(summary(lm(Y ~ Age_Weeks, data = sub_d))$r.squared, error = function(e) NA_real_)
    if (is.null(fit)) return(list(slope = NA_real_, p = NA_real_, r2 = lm_r2))
    co <- summary(fit)$coefficients
    list(slope = co["Age_Weeks", "Estimate"], p = co["Age_Weeks", "Pr(>|t|)"], r2 = lm_r2)
  }

  wt_clean  <- clean[clean$Genotype == "WT", ]
  mut_clean <- clean[clean$Genotype == "I80T/+", ]
  wt_res  <- fit_geno_lme(wt_clean)
  mut_res <- fit_geno_lme(mut_clean)

  # Full interaction LME: Y ~ Age_Weeks * Genotype + (1 | Animal)
  fit_lme <- suppressMessages(lmer(Y ~ Age_Weeks * Genotype + (1 | Animal), data = clean, REML = TRUE))
  anv_lme <- anova(fit_lme, type = 3)
  is_sing <- isSingular(fit_lme)

  p_geno <- anv_lme["Genotype", "Pr(>F)"]
  p_age  <- anv_lme["Age_Weeks", "Pr(>F)"]
  p_int  <- anv_lme["Age_Weeks:Genotype", "Pr(>F)"]
  f_int  <- anv_lme["Age_Weeks:Genotype", "F value"]
  df1_int <- anv_lme["Age_Weeks:Genotype", "NumDF"]
  df2_int <- anv_lme["Age_Weeks:Genotype", "DenDF"]

  # Interaction-gated emtrends slope comparison
  slope_diff_p <- NA_real_
  if (!is.na(p_int) && p_int < 0.05) {
    emt <- emtrends(fit_lme, pairwise ~ Genotype, var = "Age_Weeks")
    slope_diff_p <- as.data.frame(emt$contrasts)$p.value[1]
  }

  row_entry <- data.frame(
    Figure = fig_label, Subpanel = subpanel, Metric = metric_name,
    Pathway = pathway, Condition = condition,
    WT_N = nrow(wt_clean), WT_N_Animals = length(unique(wt_clean$Animal)),
    WT_Slope = wt_res$slope, WT_R2 = wt_res$r2, WT_P_Value = wt_res$p,
    I80T_N = nrow(mut_clean), I80T_N_Animals = length(unique(mut_clean$Animal)),
    I80T_Slope = mut_res$slope, I80T_R2 = mut_res$r2, I80T_P_Value = mut_res$p,
    Model = "LME (1 | Animal)", Singular = is_sing,
    ANCOVA_P_Genotype = p_geno,
    ANCOVA_P_Age = p_age,
    ANCOVA_F_Interaction = f_int,
    ANCOVA_NumDF = df1_int, ANCOVA_DenDF = df2_int,
    ANCOVA_P_Interaction = p_int,
    PostHoc_Slope_Diff_P = slope_diff_p,
    stringsAsFactors = FALSE
  )
  results_list[[length(results_list) + 1]] <<- row_entry
}

# --- 1. Intrinsic Properties ---
intr_file <- file.path(base_dir, "Physiology_Analysis", "Intrinsic_properties.csv")
if (file.exists(intr_file)) {
  df_intr <- read.csv(intr_file, stringsAsFactors = FALSE)
  record_continuous_stats("Figure 2", "Somatic Properties", "Input_Resistance_MOhm", "N/A", "Control", df_intr, "Input_Resistance_MOhm")
}

# --- 2. FI Midpoint ---
fi_file <- file.path(base_dir, "Firing_Rate", "Sigmoid_Fit_Params.csv")
if (file.exists(fi_file)) {
  df_fi <- read.csv(fi_file, stringsAsFactors = FALSE)
  val_c <- ifelse("Midpoint" %in% colnames(df_fi), "Midpoint", "FI_Midpoint")
  record_continuous_stats("Figure 2", "Somatic Excitability", "F-I Curve Midpoint (pA)", "N/A", "Control", df_fi, val_c)
}

# --- 3. Perforant GABAB Area ---
ei_file <- file.path(base_dir, "E_I_data", "E_I_amplitudes.csv")
if (file.exists(ei_file)) {
  df_ei <- read.csv(ei_file, stringsAsFactors = FALSE)
  sub_pp <- df_ei[df_ei$Pathway == "Perforant" & df_ei$ISI == 300, ]
  record_continuous_stats("Figure 4", "GABAB Area", "GABAB Area (mV·s)", "Perforant", "GABAB", sub_pp, "GABAB_Area")
}

# --- 4. Dendritic Plateau Area ---
plat_file <- file.path(base_dir, "Plateau_data", "Plateau_data.csv")
if (file.exists(plat_file)) {
  df_plat <- read.csv(plat_file, stringsAsFactors = FALSE)
  df_gab <- df_plat[grepl("Gabazine", df_plat$Condition, ignore.case = TRUE) & df_plat$Pathway == "Both", ]
  record_continuous_stats("Figure 7", "Dendritic Excitability", "Plateau Area (mV·s)", "Both Pathways", "Gabazine", df_gab, "Plateau_Area")
}

if (length(results_list) > 0) {
  out_df <- bind_rows(results_list)
  out_csv <- file.path(base_dir, "Age_Continuous_R_Stats_Results.csv")
  write.csv(out_df, out_csv, row.names = FALSE)
  cat("\n✓ Exported Continuous Age LME Stats to:", out_csv, "(", nrow(out_df), "rows)\n")
  print(out_df[, c("Metric", "WT_Slope", "WT_P_Value", "I80T_Slope", "I80T_P_Value", "ANCOVA_P_Genotype", "ANCOVA_P_Age", "ANCOVA_P_Interaction", "Singular")])
}
cat("\nDone.\n")
