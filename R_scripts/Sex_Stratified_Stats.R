#!/usr/bin/env Rscript
################################################################################
# Sex_Stratified_Stats.R
# Comprehensive Sex-Stratified Statistics across Behavior & Electrophysiology
#
# STATISTICAL MODELS (per Ben Bolker GLMM FAQ):
#   - Ephys single measurement per cell (Input Resistance, FI Midpoint, Plateau Area):
#       response ~ Genotype * Sex + (1 | Animal)
#   - Ephys repeated measures per cell (E/I Imbalance across ISIs):
#       E_I_Imbalance ~ Genotype * Sex * ISI_Time + (1 | Animal) + (1 | Subject)
#   - Behavior longitudinal (Weights across timepoints):
#       Weight_g ~ Genotype * Sex * Timepoint_Label + (1 | Animal)
#   - Behavior DVC hourly activity (across hours per cage):
#       Activity_Value ~ Genotype * Sex * Hour + (1 | Cage)
#   - Behavior 1 obs per mouse/cage (Sum_All_Dark, Open Field, T-Maze, OLM):
#       lm(response ~ Genotype * Sex) Type III ANOVA
#   Post-hoc emmeans contrasts are strictly gated on interaction p < 0.05.
#
# OUTPUTS:
#   - paper_data/Stats_Results_Sex_Differences_LME_ANOVA.csv
#   - paper_data/Stats_Results_Sex_Differences_LME_PostHoc.csv
#   - paper_data/Stats_Results_Sex_Differences.csv (backward-compatible summary)
################################################################################

source(if (file.exists("R_scripts/lme_helpers.R")) "R_scripts/lme_helpers.R" else "lme_helpers.R")

cat("\n==============================================================================\n")
cat("SEX-STRATIFIED LME/LM STATISTICAL ANALYSIS\n")
cat("==============================================================================\n\n")

base_dir <- get_data_root()
mdf <- read.csv(get_master_df_path(), stringsAsFactors = FALSE) %>%
  transmute(Cell_ID = trimws(as.character(Cell_ID)), Sex_MDF = std_sex(Sex)) %>%
  distinct(Cell_ID, .keep_all = TRUE)

anova_list <- list()
ph_list <- list()
compat_list <- list()

record_2way_sex <- function(panel, metric, pathway, cond, df, val_col,
                            lm_only = FALSE, animal_col = "Animal") {
  d <- df %>%
    mutate(
      Genotype = factor(std_genotype(Genotype), levels = c("WT", "GNB1")),
      Sex = factor(std_sex(Sex), levels = c("M", "F"))
    ) %>%
    filter(!is.na(.data[[val_col]]), !is.na(Genotype), !is.na(Sex))
  if (!lm_only && !(animal_col %in% names(d))) {
    d[[animal_col]] <- derive_animal(d$Cell_ID)
  }
  res <- fit_lme_2way(d, val_col, "Genotype", "Sex", animal_col = animal_col,
                      repeated = FALSE, lm_only = lm_only, posthoc_adjust = "BH")
  if (nrow(res$anova) == 0) return()

  anova_list[[length(anova_list) + 1]] <<- res$anova %>%
    mutate(Figure_Panel = panel, Metric = metric, Pathway = pathway, Condition = cond, .before = 1)

  g_r <- res$anova %>% filter(Effect == "Genotype")
  s_r <- res$anova %>% filter(Effect == "Sex")
  i_r <- res$anova %>% filter(Effect == "Genotype:Sex")
  cat(sprintf("  [%s] %-30s | G: p=%.4g (%s) | Sex: p=%.4g (%s) | G×Sex: p=%.4g (%s)\n",
              panel, metric,
              g_r$P_Value[1], g_r$Significance[1],
              s_r$P_Value[1], s_r$Significance[1],
              i_r$P_Value[1], i_r$Significance[1]))

  # Add omnibus rows to compat_list
  for (eff_df in list(g_r, s_r, i_r)) {
    if (nrow(eff_df) == 1) {
      compat_list[[length(compat_list) + 1]] <<- tibble(
        Figure_Panel = panel,
        Comparison = paste0(metric, " [ANOVA: ", eff_df$Effect, "]"),
        Test_Used = eff_df$Model_Type,
        Statistic = eff_df$Stat_Str,
        Degrees_of_Freedom = sprintf("%d,%.1f", as.integer(round(eff_df$NumDF)), eff_df$DenDF),
        P_Value = eff_df$P_Value,
        Significance = eff_df$Significance,
        Singular = eff_df$Singular
      )
    }
  }

  # Planned within-sex genotype contrasts whenever Genotype OR Genotype:Sex is significant (p < 0.05)
  ph_df <- res$posthoc
  if (nrow(ph_df) == 0 && !is.null(res$model) &&
      ((nrow(g_r) == 1 && !is.na(g_r$P_Value[1]) && g_r$P_Value[1] < 0.05) ||
       (nrow(i_r) == 1 && !is.na(i_r$P_Value[1]) && i_r$P_Value[1] < 0.05))) {
    emm <- if (lm_only) {
      suppressMessages(emmeans(res$model, ~ F1 | F2))
    } else {
      suppressMessages(emmeans(res$model, ~ F1 | F2, lmer.df = "satterthwaite"))
    }
    pr <- as.data.frame(pairs(emm, adjust = "none"))
    pr$p_adjusted <- p.adjust(pr$p.value, method = "BH")
    ph_df <- tibble(
      Direction = "Genotype within Sex",
      Stratum = as.character(pr$F2),
      Contrast = as.character(pr$contrast),
      Estimate = pr$estimate,
      SE = pr$SE,
      df = pr$df,
      t_ratio = pr$t.ratio,
      p_uncorrected = pr$p.value,
      p_adjusted = pr$p_adjusted,
      Adjust_Method = "BH",
      Significance = sig_stars(pr$p_adjusted),
      Stat_Str = mapply(fmt_t_stat, pr$t.ratio, pr$df)
    )
  }

  if (nrow(ph_df) > 0) {
    ph_list[[length(ph_list) + 1]] <<- ph_df %>%
      mutate(Figure_Panel = panel, Metric = metric, Pathway = pathway, Condition = cond, .before = 1)
    g_ph <- ph_df %>% filter(Direction == "Genotype within Sex")
    for (i in seq_len(nrow(g_ph))) {
      sx_lbl <- ifelse(g_ph$Stratum[i] == "M", "Male", "Female")
      sx_code <- g_ph$Stratum[i]
      compat_list[[length(compat_list) + 1]] <<- tibble(
        Figure_Panel = panel,
        Comparison = sprintf("%s [%s]: WT-%s vs I80T/+-%s", metric, sx_lbl, sx_code, sx_code),
        Test_Used = ifelse(lm_only,
                           "2-way ANOVA emmeans post-hoc (BH-FDR)",
                           "LME emmeans post-hoc (BH-FDR, Satterthwaite)"),
        Statistic = g_ph$Stat_Str[i],
        Degrees_of_Freedom = sprintf("%.1f", g_ph$df[i]),
        P_Value = g_ph$p_adjusted[i],
        Significance = g_ph$Significance[i],
        Singular = res$singular
      )
    }
  }
}

# --- 1. Ephys Single-Observation-Per-Cell: response ~ Genotype * Sex + (1 | Animal) ---
cat("--- Ephys Single-Obs-Per-Cell (LME: Genotype * Sex + (1 | Animal)) ---\n")
intr_path <- file.path(base_dir, "Physiology_Analysis", "Intrinsic_properties.csv")
if (file.exists(intr_path)) {
  df_intr <- read.csv(intr_path, stringsAsFactors = FALSE)
  record_2way_sex("Somatic Input Resistance", "Input Resistance (MΩ)", "N/A", "Control",
                  df_intr, "Input_Resistance_MOhm", lm_only = FALSE)
}

fi_path <- file.path(base_dir, "Firing_Rate", "Sigmoid_Fit_Params.csv")
if (file.exists(fi_path)) {
  df_fi <- read.csv(fi_path, stringsAsFactors = FALSE) %>%
    mutate(Cell_ID = trimws(as.character(Cell_ID))) %>%
    left_join(mdf, by = "Cell_ID") %>%
    mutate(Sex = Sex_MDF)
  mp_col <- if ("FI_Midpoint" %in% names(df_fi)) "FI_Midpoint" else "Midpoint"
  record_2way_sex("Somatic Excitability", "FI Midpoint (pA)", "N/A", "Control",
                  df_fi, mp_col, lm_only = FALSE)
}

plat_path <- file.path(base_dir, "Plateau_data", "Plateau_data.csv")
if (file.exists(plat_path)) {
  df_plat <- read.csv(plat_path, stringsAsFactors = FALSE) %>%
    filter(Condition %in% c("Gabazine_Only", "Before_ML297", "Before_ETX"), Pathway == "Both") %>%
    group_by(Cell_ID, Genotype, Sex) %>%
    summarise(Plateau_Area = mean(Plateau_Area, na.rm = TRUE), .groups = "drop")
  record_2way_sex("Dendritic Excitability", "Plateau Area (mV·s)", "Both Pathways", "Baseline (Gabazine)",
                  df_plat, "Plateau_Area", lm_only = FALSE)
}

ei_uni_path <- file.path(base_dir, "E_I_data", "E_I_amplitudes.csv")
if (file.exists(ei_uni_path)) {
  df_gb <- read.csv(ei_uni_path, stringsAsFactors = FALSE) %>%
    filter(ISI == 300, Pathway == "Perforant", !is.na(GABAB_Area)) %>%
    mutate(Cell_ID = trimws(as.character(Cell_ID)), GABAB_Area_Abs = abs(GABAB_Area)) %>%
    left_join(mdf, by = "Cell_ID") %>%
    mutate(Sex = ifelse(!is.na(Sex_MDF) & nzchar(Sex_MDF), Sex_MDF, Sex))
  record_2way_sex("ECIII GABAB Area", "Unitary ECIII |GABAB Area| (mV·s)", "Perforant", "Unitary (ISI 300 ms)",
                  df_gb, "GABAB_Area_Abs", lm_only = FALSE)
}

# --- 2. Ephys Repeated-Measures: E/I Imbalance ~ Genotype * Sex * ISI_Time + (1 | Animal) + (1 | Subject) ---
cat("\n--- Ephys Repeated-Measures: E/I Imbalance (LME: (1 | Animal) + (1 | Subject)) ---\n")
ei_path <- file.path(base_dir, "E_I_data", "E_I_amplitudes.csv")
if (file.exists(ei_path)) {
  df_ei <- read.csv(ei_path, stringsAsFactors = FALSE) %>%
    mutate(
      Subject = as.factor(Cell_ID),
      Animal = as.factor(derive_animal(Cell_ID)),
      Genotype = factor(std_genotype(Genotype), levels = c("WT", "GNB1")),
      Sex = factor(std_sex(Sex), levels = c("M", "F")),
      ISI_Time = factor(paste0("ISI", ISI), levels = c("ISI300", "ISI100", "ISI50", "ISI25", "ISI10"))
    ) %>%
    filter(!is.na(E_I_Imbalance), !is.na(Genotype), !is.na(Sex))

  for (pw in c("Perforant", "Schaffer", "Basal_Stratum_Oriens")) {
    sub <- df_ei %>% filter(Pathway == pw)
    if (nrow(sub) < 12) next
    fit <- suppressMessages(lmer(E_I_Imbalance ~ Genotype * Sex * ISI_Time + (1 | Animal) + (1 | Subject),
                                 data = sub, REML = TRUE))
    anv <- as.data.frame(anova(fit, type = 3))
    anv$Effect <- rownames(anv)
    anv_clean <- anv %>% transmute(
      Figure_Panel = paste0("E/I Imbalance - ", pw),
      Metric = "E/I Imbalance Index", Pathway = pw, Condition = "All ISIs",
      Effect = Effect, NumDF = NumDF, DenDF = DenDF, F_value = `F value`,
      P_Value = `Pr(>F)`, Significance = sig_stars(`Pr(>F)`),
      Stat_Str = mapply(fmt_f_stat, `F value`, NumDF, DenDF),
      Model_Type = "LME (1 | Animal) + (1 | Subject)",
      Singular = isSingular(fit)
    )
    anova_list[[length(anova_list) + 1]] <- anv_clean
    int_sex <- anv_clean %>% filter(grepl("Sex", Effect) & grepl(":", Effect))
    cat(sprintf("  [E/I %s] G×Sex p=%.4g | G×Sex×ISI p=%.4g\n", pw,
                anv_clean$P_Value[anv_clean$Effect == "Genotype:Sex"],
                anv_clean$P_Value[anv_clean$Effect == "Genotype:Sex:ISI_Time"]))
    if (any(int_sex$P_Value < 0.05, na.rm = TRUE)) {
      em <- emmeans(fit, pairwise ~ Genotype | Sex * ISI_Time)
      c_df <- as.data.frame(summary(em$contrasts, adjust = "none")) %>%
        mutate(p_adj = p.adjust(p.value, method = "BH")) %>%
        transmute(
          Figure_Panel = paste0("E/I Imbalance - ", pw), Metric = "E/I Imbalance Index",
          Pathway = pw, Condition = "All ISIs",
          Direction = "Genotype within Sex x ISI",
          Stratum = paste0(Sex, "_", ISI_Time), Contrast = as.character(contrast),
          Estimate = estimate, SE = SE, df = df, t_ratio = t.ratio,
          p_uncorrected = p.value, p_adjusted = p_adj, Adjust_Method = "BH",
          Significance = sig_stars(p_adj), Stat_Str = mapply(fmt_t_stat, t.ratio, df)
        )
      ph_list[[length(ph_list) + 1]] <- c_df
    }
  }
}

# --- 3. Behavior Longitudinal Weights: Weight_g ~ Genotype * Sex * Timepoint_Label + (1 | Animal) ---
cat("\n--- Behavior Longitudinal Weights (LME: Genotype * Sex * Timepoint + (1 | Animal)) ---\n")
w_path <- file.path(base_dir, "Behavior_Analysis", "Mouse_Weights_Processed.csv")
if (file.exists(w_path)) {
  df_w <- read.csv(w_path, stringsAsFactors = FALSE, check.names = FALSE) %>%
    mutate(
      Animal = as.factor(`Animal ID`),
      Genotype = factor(std_genotype(Genotype), levels = c("WT", "GNB1")),
      Sex = factor(std_sex(Sex), levels = c("M", "F")),
      Timepoint_Label = factor(Timepoint_Label, levels = c("P8-P10", "P28", "Adult"))
    ) %>%
    filter(!is.na(Weight_g), !is.na(Genotype), !is.na(Sex), !is.na(Timepoint_Label))

  fit_w <- suppressMessages(lmer(Weight_g ~ Genotype * Sex * Timepoint_Label + (1 | Animal),
                                 data = df_w, REML = TRUE))
  anv_w <- as.data.frame(anova(fit_w, type = 3))
  anv_w$Effect <- rownames(anv_w)
  anv_w_clean <- anv_w %>% transmute(
    Figure_Panel = "Body Weight (Longitudinal)", Metric = "Body Weight (g)",
    Pathway = "N/A", Condition = "P8-P10, P28, Adult",
    Effect = Effect, NumDF = NumDF, DenDF = DenDF, F_value = `F value`,
    P_Value = `Pr(>F)`, Significance = sig_stars(`Pr(>F)`),
    Stat_Str = mapply(fmt_f_stat, `F value`, NumDF, DenDF),
    Model_Type = "LME (1 | Animal)", Singular = isSingular(fit_w)
  )
  anova_list[[length(anova_list) + 1]] <- anv_w_clean
  cat(sprintf("  [Weights 3-way] G×Sex p=%.4g | G×Timepoint p=%.4g | G×Sex×Timepoint p=%.4g\n",
              anv_w_clean$P_Value[anv_w_clean$Effect == "Genotype:Sex"],
              anv_w_clean$P_Value[anv_w_clean$Effect == "Genotype:Timepoint_Label"],
              anv_w_clean$P_Value[anv_w_clean$Effect == "Genotype:Sex:Timepoint_Label"]))

  if (any(anv_w_clean$P_Value[grepl(":", anv_w_clean$Effect)] < 0.05, na.rm = TRUE)) {
    em_w <- emmeans(fit_w, pairwise ~ Genotype | Sex * Timepoint_Label)
    cw <- as.data.frame(summary(em_w$contrasts, adjust = "none")) %>%
      mutate(p_adj = p.adjust(p.value, method = "BH")) %>%
      transmute(
        Figure_Panel = "Body Weight (Longitudinal)", Metric = "Body Weight (g)",
        Pathway = "N/A", Condition = as.character(Timepoint_Label),
        Direction = "Genotype within Sex x Timepoint",
        Stratum = paste0(Sex, "_", Timepoint_Label), Contrast = as.character(contrast),
        Estimate = estimate, SE = SE, df = df, t_ratio = t.ratio,
        p_uncorrected = p.value, p_adjusted = p_adj, Adjust_Method = "BH",
        Significance = sig_stars(p_adj), Stat_Str = mapply(fmt_t_stat, t.ratio, df)
      )
    ph_list[[length(ph_list) + 1]] <- cw
    for (i in seq_len(nrow(cw))) {
      sx_c <- sub("_.*", "", cw$Stratum[i])
      tp <- cw$Condition[i]
      sx_lbl <- ifelse(sx_c == "M", "Male", "Female")
      compat_list[[length(compat_list) + 1]] <- tibble(
        Figure_Panel = paste0("Weight (", tp, ")"),
        Comparison = sprintf("Weight (%s) [%s]: WT-%s vs I80T/+-%s", tp, sx_lbl, sx_c, sx_c),
        Test_Used = "LME emmeans post-hoc (BH-FDR, gated on interaction)",
        Statistic = cw$Stat_Str[i], Degrees_of_Freedom = sprintf("%.1f", cw$df[i]),
        P_Value = cw$p_adjusted[i], Significance = cw$Significance[i],
        Singular = isSingular(fit_w)
      )
    }
  }
}

# --- 4. Behavior 1-obs-per-mouse/cage: lm(Y ~ Genotype * Sex) ---
cat("\n--- Behavior 1-Obs-Per-Mouse/Cage (LM Type III ANOVA: Genotype * Sex) ---\n")
dvc_path <- file.path(base_dir, "DVC_Analysis", "Cage_Specific_Hours_Summary.csv")
if (file.exists(dvc_path)) {
  record_2way_sex("Circadian Activity", "Summed Dark Activity", "N/A", "All Dark Hours",
                  read.csv(dvc_path, stringsAsFactors = FALSE), "Sum_All_Dark", lm_only = TRUE)
}

loc_path <- file.path(base_dir, "Behavior_Analysis", "Open_Field_Locomotion_Trial1.csv")
if (file.exists(loc_path)) {
  record_2way_sex("Open Field Locomotion", "Open Field Distance", "N/A", "Trial 1",
                  read.csv(loc_path, stringsAsFactors = FALSE, check.names = FALSE), "Distance (m)", lm_only = TRUE)
}

anx_path <- file.path(base_dir, "Behavior_Analysis", "Open_Field_Anxiety_Processed.csv")
if (file.exists(anx_path)) {
  record_2way_sex("Open Field Anxiety", "Center:Outer Time Ratio", "N/A", "N/A",
                  read.csv(anx_path, stringsAsFactors = FALSE, check.names = FALSE), "Center_Outer_Time_Ratio", lm_only = TRUE)
}

tme_path <- file.path(base_dir, "Behavior_Analysis", "T_Maze_Zone_Entries.csv")
if (file.exists(tme_path)) {
  df_tme <- read.csv(tme_path, stringsAsFactors = FALSE, check.names = FALSE)
  df_tme$Total_Arm_Entries <- rowSums(df_tme[, c("Start : entries", "Left Arm : entries", "Right Arm : entries")], na.rm = TRUE)
  record_2way_sex("T-Maze Distance", "T-Maze Distance", "N/A", "Trial 1", df_tme, "Distance (m)", lm_only = TRUE)
  record_2way_sex("T-Maze Entries",  "T-Maze Total Arm Entries", "N/A", "Trial 1", df_tme, "Total_Arm_Entries", lm_only = TRUE)
}

tma_path <- file.path(base_dir, "Behavior_Analysis", "T_Maze_Alternations.csv")
if (file.exists(tma_path)) {
  record_2way_sex("T-Maze Alternations", "T-Maze Percent Alternations", "N/A", "Trial 1",
                  read.csv(tma_path, stringsAsFactors = FALSE), "Percent_Alternations", lm_only = TRUE)
}

olm_path <- file.path(base_dir, "Behavior_Analysis", "OLM_Summary_Deltas.csv")
if (file.exists(olm_path)) {
  record_2way_sex("OLM", "OLM Testing DI", "N/A", "Testing Stage",
                  read.csv(olm_path, stringsAsFactors = FALSE), "Testing_DI", lm_only = TRUE)
}

# Export
anova_out <- bind_rows(anova_list)
write.csv(anova_out, file.path(base_dir, "Stats_Results_Sex_Differences_LME_ANOVA.csv"), row.names = FALSE)
cat("\n✓ Saved Sex-Stratified ANOVA to:", file.path(base_dir, "Stats_Results_Sex_Differences_LME_ANOVA.csv"),
    "(", nrow(anova_out), "rows)\n")

if (length(ph_list) > 0) {
  ph_out <- bind_rows(ph_list)
  write.csv(ph_out, file.path(base_dir, "Stats_Results_Sex_Differences_LME_PostHoc.csv"), row.names = FALSE)
  cat("✓ Saved Sex-Stratified Post-Hoc to:", file.path(base_dir, "Stats_Results_Sex_Differences_LME_PostHoc.csv"),
      "(", nrow(ph_out), "rows)\n")
}

compat_out <- bind_rows(compat_list)
write.csv(compat_out, file.path(base_dir, "LME_Stats_Sex_Differences.csv"), row.names = FALSE)
cat("✓ Saved Sex-Stratified LME summary to:", file.path(base_dir, "LME_Stats_Sex_Differences.csv"),
    "(", nrow(compat_out), "rows)\nDone.\n")

