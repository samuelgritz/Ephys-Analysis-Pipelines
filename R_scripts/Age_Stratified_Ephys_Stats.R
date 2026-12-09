#!/usr/bin/env Rscript
################################################################################
# Age_Stratified_Ephys_Stats.R
# Age-Stratified Ephys Analysis & LME Modeling (6-9 weeks vs 10-12 weeks)
#
# STATISTICAL MODEL (single value per cell):
#   response ~ Genotype * Age_Group + (1 | Animal)
#   Type III ANOVA (lmerTest, Satterthwaite df) + interaction-gated emmeans
#   post-hoc (BH-FDR) whenever Genotype:Age_Group p < 0.05.
#
# OUTPUTS:
#   - paper_data/Age_Stratified_R_Stats_Results.csv   (backward-compatible)
#   - paper_data/Age_Stratified_LME_PostHoc.csv       (emmeans when interaction p < 0.05)
################################################################################

source(if (file.exists("R_scripts/lme_helpers.R")) "R_scripts/lme_helpers.R" else "lme_helpers.R")

cat("\n==============================================================================\n")
cat("AGE-STRATIFIED EPHYS STATISTICAL ANALYSIS (R / lmerTest LME: (1 | Animal))\n")
cat("==============================================================================\n\n")

base_dir <- get_data_root()
mdf <- read.csv(get_master_df_path(), stringsAsFactors = FALSE)
mdf$Cell_ID <- trimws(as.character(mdf$Cell_ID))
mdf$Age_Weeks <- suppressWarnings(as.numeric(mdf$Mouse.Age..weeks.))
mdf$Age_Group <- ifelse(!is.na(mdf$Age_Weeks) & mdf$Age_Weeks <= 9, "6-9 weeks",
                 ifelse(!is.na(mdf$Age_Weeks) & mdf$Age_Weeks >= 10, "10-12 weeks", NA))

mdf_map <- mdf[, c("Cell_ID", "Age_Group", "Age_Weeks")]
mdf_map <- mdf_map[!duplicated(mdf_map$Cell_ID), ]

results_list <- list()
posthoc_list <- list()

record_lme <- function(fig_label, subpanel, metric_name, pathway, condition, df_sub, val_col) {
  df_sub$Cell_ID  <- trimws(as.character(df_sub$Cell_ID))
  df_sub$Genotype <- ifelse(std_genotype(df_sub$Genotype) == "GNB1", "I80T/+", std_genotype(df_sub$Genotype))

  if (!"Age_Group" %in% colnames(df_sub)) {
    df_sub <- merge(df_sub, mdf_map, by = "Cell_ID", all.x = TRUE)
  }
  df_sub$Animal <- derive_animal(df_sub$Cell_ID)

  clean <- df_sub[!is.na(df_sub$Age_Group) & !is.na(df_sub[[val_col]]) & df_sub$Genotype %in% c("WT", "I80T/+"), ]
  if (nrow(clean) < 8) return(NULL)

  clean$Genotype  <- factor(clean$Genotype, levels = c("WT", "I80T/+"))
  clean$Age_Group <- factor(clean$Age_Group, levels = c("6-9 weeks", "10-12 weeks"))

  res <- fit_lme_2way(clean, val_col, "Genotype", "Age_Group", animal_col = "Animal",
                      repeated = FALSE, posthoc_adjust = "BH")
  anv <- res$anova
  if (nrow(anv) == 0) return(NULL)

  get_eff <- function(eff, col) {
    v <- anv[[col]][anv$Effect == eff]
    if (length(v) == 1) v else NA_real_
  }
  f_geno <- get_eff("Genotype", "F_value");  p_geno <- get_eff("Genotype", "P_Value");  den_geno <- get_eff("Genotype", "DenDF")
  f_age  <- get_eff("Age_Group", "F_value"); p_age  <- get_eff("Age_Group", "P_Value"); den_age  <- get_eff("Age_Group", "DenDF")
  f_int  <- get_eff("Genotype:Age_Group", "F_value"); p_int <- get_eff("Genotype:Age_Group", "P_Value"); den_int <- get_eff("Genotype:Age_Group", "DenDF")

  # Planned within-age emmeans post-hoc whenever Genotype OR Genotype:Age_Group is significant (p < 0.05)
  p_ph_geno_6_9 <- NA_real_; p_ph_geno_10_12 <- NA_real_
  stat_ph_geno_6_9 <- NA_character_; stat_ph_geno_10_12 <- NA_character_
  p_ph_wt_age <- NA_real_;   p_ph_mut_age <- NA_real_
  ph_df <- res$posthoc
  if (nrow(ph_df) == 0 && !is.null(res$model) &&
      ((!is.na(p_geno) && p_geno < 0.05) || (!is.na(p_int) && p_int < 0.05))) {
    emm <- suppressMessages(emmeans(res$model, ~ F1 | F2, lmer.df = "satterthwaite"))
    pr <- as.data.frame(pairs(emm, adjust = "none"))
    pr$p_adjusted <- p.adjust(pr$p.value, method = "BH")
    ph_df <- tibble(
      Direction = "Genotype within Age_Group",
      Stratum = as.character(pr$F2),
      Contrast = as.character(pr$contrast),
      Estimate = pr$estimate, SE = pr$SE, df = pr$df, t_ratio = pr$t.ratio,
      p_uncorrected = pr$p.value, p_adjusted = pr$p_adjusted,
      Adjust_Method = "BH",
      Significance = sig_stars(pr$p_adjusted),
      Stat_Str = mapply(fmt_t_stat, pr$t.ratio, pr$df)
    )
  }
  if (nrow(ph_df) > 0) {
    ph <- ph_df %>%
      mutate(Figure = fig_label, Subpanel = subpanel, Metric = metric_name,
             Pathway = pathway, Condition = condition,
             Genotype_P = p_geno, Interaction_P = p_int)
    posthoc_list[[length(posthoc_list) + 1]] <<- ph

    g_ph <- ph_df %>% filter(Direction == "Genotype within Age_Group")
    a_ph <- ph_df %>% filter(Direction == "Age_Group within Genotype")
    if (any(g_ph$Stratum == "6-9 weeks")) {
      p_ph_geno_6_9    <- g_ph$p_adjusted[g_ph$Stratum == "6-9 weeks"][1]
      stat_ph_geno_6_9 <- g_ph$Stat_Str[g_ph$Stratum == "6-9 weeks"][1]
    }
    if (any(g_ph$Stratum == "10-12 weeks")) {
      p_ph_geno_10_12    <- g_ph$p_adjusted[g_ph$Stratum == "10-12 weeks"][1]
      stat_ph_geno_10_12 <- g_ph$Stat_Str[g_ph$Stratum == "10-12 weeks"][1]
    }
    if (any(a_ph$Stratum == "WT"))          p_ph_wt_age     <- a_ph$p_adjusted[a_ph$Stratum == "WT"][1]
    if (any(a_ph$Stratum == "I80T/+"))      p_ph_mut_age    <- a_ph$p_adjusted[a_ph$Stratum == "I80T/+"][1]
  }

  # Across-age Mann-Whitney (kept alongside LME)
  wt_6_9    <- clean[clean$Age_Group == "6-9 weeks" & clean$Genotype == "WT", val_col]
  wt_10_12  <- clean[clean$Age_Group == "10-12 weeks" & clean$Genotype == "WT", val_col]
  mut_6_9   <- clean[clean$Age_Group == "6-9 weeks" & clean$Genotype == "I80T/+", val_col]
  mut_10_12 <- clean[clean$Age_Group == "10-12 weeks" & clean$Genotype == "I80T/+", val_col]
  p_wt_age_mw  <- if (length(wt_6_9) > 0 && length(wt_10_12) > 0) wilcox.test(wt_6_9, wt_10_12, exact = FALSE)$p.value else NA_real_
  p_mut_age_mw <- if (length(mut_6_9) > 0 && length(mut_10_12) > 0) wilcox.test(mut_6_9, mut_10_12, exact = FALSE)$p.value else NA_real_

  for (ag in c("6-9 weeks", "10-12 weeks")) {
    sub_ag <- clean[clean$Age_Group == ag, ]
    wt_sub <- sub_ag[sub_ag$Genotype == "WT", ]
    mut_sub <- sub_ag[sub_ag$Genotype == "I80T/+", ]
    wt_vals <- wt_sub[[val_col]]; mut_vals <- mut_sub[[val_col]]
    wt_n <- length(wt_vals); mut_n <- length(mut_vals)

    # Mann-Whitney U within age (kept alongside LME)
    u_stat <- NA_real_; p_mw <- NA_real_
    if (wt_n > 0 && mut_n > 0) {
      mw <- wilcox.test(wt_vals, mut_vals, exact = FALSE)
      u_stat <- as.numeric(mw$statistic); p_mw <- mw$p.value
    }

    p_curr <- if (ag == "6-9 weeks") p_ph_geno_6_9 else p_ph_geno_10_12
    stat_curr <- if (ag == "6-9 weeks") stat_ph_geno_6_9 else stat_ph_geno_10_12
    row_entry <- data.frame(
      Figure = fig_label, Subpanel = subpanel, Metric = metric_name,
      Pathway = pathway, Condition = condition, Age_Group = ag,
      WT_Mean = mean(wt_vals, na.rm = TRUE),
      WT_SEM = if (wt_n > 1) sd(wt_vals, na.rm = TRUE) / sqrt(wt_n) else NA_real_,
      WT_N = wt_n, WT_N_Animals = length(unique(wt_sub$Animal)),
      I80T_Mean = mean(mut_vals, na.rm = TRUE),
      I80T_SEM = if (mut_n > 1) sd(mut_vals, na.rm = TRUE) / sqrt(mut_n) else NA_real_,
      I80T_N = mut_n, I80T_N_Animals = length(unique(mut_sub$Animal)),
      Model = "LME (1 | Animal)", Singular = isTRUE(res$singular),
      ANOVA_F_Genotype = f_geno, ANOVA_DenDF_Genotype = den_geno, ANOVA_P_Genotype = p_geno,
      ANOVA_F_Age = f_age, ANOVA_DenDF_Age = den_age, ANOVA_P_Age = p_age,
      ANOVA_F_Interaction = f_int, ANOVA_DenDF_Interaction = den_int, ANOVA_P_Interaction = p_int,
      LME_Emmeans_Stat_WithinAge = stat_curr,
      LME_Emmeans_P_WithinAge = p_curr,
      LME_Emmeans_P_WT_Age = p_ph_wt_age,
      LME_Emmeans_P_Mutant_Age = p_ph_mut_age,
      Tukey_P_WithinAge = p_curr,
      Tukey_P_WT_Age = p_ph_wt_age,
      Tukey_P_Mutant_Age = p_ph_mut_age,
      PostHoc_MW_U = u_stat,
      PostHoc_P_Value = p_mw,
      PostHoc_Sig = sig_stars(p_mw),
      AcrossAge_WT_P_Value = p_wt_age_mw,
      AcrossAge_Mutant_P_Value = p_mut_age_mw,
      stringsAsFactors = FALSE
    )
    results_list[[length(results_list) + 1]] <<- row_entry
  }
}

# --- 1. Intrinsic Properties (Figure 2) ---
cat("Analyzing Intrinsic Properties (Figure 2) ...\n")
intr_file <- file.path(base_dir, "Physiology_Analysis", "Intrinsic_properties.csv")
if (file.exists(intr_file)) {
  df_intr <- read.csv(intr_file, stringsAsFactors = FALSE, check.names = FALSE)
  for (col_name in c("Input_Resistance_MOhm", "Vm rest/start (mV)", "Access Resistance (From Whole Cell V-Clamp)", "Voltage_sag")) {
    if (col_name %in% colnames(df_intr)) {
      record_lme("Figure 2", "Somatic Properties", col_name, "N/A", "Control", df_intr, col_name)
    }
  }
}

# --- 2. FI Midpoint (Figure 2) ---
cat("Analyzing F-I Midpoint (Figure 2) ...\n")
fi_file <- file.path(base_dir, "Firing_Rate", "Sigmoid_Fit_Params.csv")
if (file.exists(fi_file)) {
  df_fi <- read.csv(fi_file, stringsAsFactors = FALSE)
  val_c <- ifelse("Midpoint" %in% colnames(df_fi), "Midpoint", "FI_Midpoint")
  if (val_c %in% colnames(df_fi)) {
    record_lme("Figure 2", "Somatic Excitability", "F-I Curve Midpoint (pA)", "N/A", "Control", df_fi, val_c)
  }
}

# --- 3. Unitary EPSP & Inhibition (Figure 4) ---
cat("Analyzing Unitary E:I (Figure 4) ...\n")
ei_file <- file.path(base_dir, "E_I_data", "E_I_amplitudes.csv")
if (file.exists(ei_file)) {
  df_ei <- read.csv(ei_file, stringsAsFactors = FALSE)
  for (pw in c("Perforant", "Schaffer", "Basal_Stratum_Oriens")) {
    sub_pw <- df_ei[df_ei$Pathway == pw & df_ei$ISI == 300, ]
    if (nrow(sub_pw) > 0) {
      if ("Gabazine_Amplitude" %in% colnames(sub_pw))
        record_lme("Figure 4", "Unitary EPSP", "Gabazine EPSP Amplitude (mV)", pw, "Gabazine", sub_pw, "Gabazine_Amplitude")
      if ("Estimated_Inhibition_Amplitude" %in% colnames(sub_pw))
        record_lme("Figure 4", "Unitary Inhibition", "GABAA Inhibition Amplitude (mV)", pw, "Estimated Inhibition", sub_pw, "Estimated_Inhibition_Amplitude")
      if ("GABAB_Area" %in% colnames(sub_pw)) {
        record_lme("Figure 5", "GABAB Area", "GABAB Area (mV·s)", pw, "GABAB", sub_pw, "GABAB_Area")
        sub_pw_abs <- sub_pw %>% mutate(GABAB_Area_Abs = abs(GABAB_Area))
        if (pw == "Perforant") {
          record_lme("Supplemental Figure 7", "ECIII GABAB Area", "Unitary ECIII |GABAB Area| (mV·s)", pw, "ISI 300 ms", sub_pw_abs, "GABAB_Area_Abs")
        }
      }
      if ("E_I_Imbalance" %in% colnames(sub_pw))
        record_lme("Figure 4", "E/I Imbalance Index", "E/I Imbalance Index (ISI 300ms)", pw, "Control", sub_pw, "E_I_Imbalance")
    }
  }
}

# --- 4. Dendritic Plateau Area (Figure 8 / Supp Fig 7 full 60-cell baseline cohort) ---
cat("Analyzing Dendritic Plateau Area (Figure 8 / Supp Fig 7) ...\n")
plat_file <- file.path(base_dir, "Plateau_data", "Plateau_data.csv")
if (file.exists(plat_file)) {
  df_plat <- read.csv(plat_file, stringsAsFactors = FALSE)
  df_gab <- df_plat %>%
    filter(Condition %in% c("Gabazine_Only", "Before_ML297", "Before_ETX"), Pathway == "Both") %>%
    group_by(Cell_ID, Genotype) %>%
    summarise(Plateau_Area = mean(Plateau_Area, na.rm = TRUE), .groups = "drop")
  if (nrow(df_gab) > 0 && "Plateau_Area" %in% colnames(df_gab)) {
    record_lme("Figure 8", "Dendritic Excitability", "Plateau Area (mV·s)", "Both Pathways", "Baseline (10 µM Gabazine)", df_gab, "Plateau_Area")
  }
}

if (length(results_list) > 0) {
  out_df <- bind_rows(results_list)
  out_csv <- file.path(base_dir, "Age_Stratified_R_Stats_Results.csv")
  write.csv(out_df, out_csv, row.names = FALSE)
  cat("\n✓ Exported Age-Stratified R LME Stats to:", out_csv, "(", nrow(out_df), "rows)\n")
}
if (length(posthoc_list) > 0) {
  ph_df <- bind_rows(posthoc_list)
  ph_csv <- file.path(base_dir, "Age_Stratified_LME_PostHoc.csv")
  write.csv(ph_df, ph_csv, row.names = FALSE)
  cat("✓ Exported Interaction-Gated Age-Stratified Post-Hoc to:", ph_csv, "(", nrow(ph_df), "rows)\n")
} else {
  cat("  (No Age_Group:Genotype interactions reached p < 0.05; no post-hoc contrasts triggered.)\n")
}
cat("\nDone.\n")
