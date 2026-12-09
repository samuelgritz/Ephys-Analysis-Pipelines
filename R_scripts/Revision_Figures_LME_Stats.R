#!/usr/bin/env Rscript
################################################################################
# Revision_Figures_LME_Stats.R
# All Revision & Supplemental Figure Statistics (R / lmerTest LME)
#
# COVERS:
#   1. New Figure 8 (Tertiapin-Q Plateau, Tertiapin-Q Unitary GABAB, Tertiapin-Q Rin)
#   2. Supp Fig S1: ML297 Input Resistance & Resting Vm (Paired & Delta)
#   3. Supp Fig S2: Stimulation Amplitudes (Perforant, Schaffer, Stratum Oriens, Ch1, Ch2)
#   4. Supp Fig S3: ETX Original, Revision, and Combined (Plateau & Unitary GABAB)
#                   + Original vs Revision cohort comparison
#   5. Revision Unitary E:I (R3) & Frequency-Dependent E:I (R5)
#   6. Supplemental Protein Levels (Western blot, N=3/group -> 1 obs/mouse LM)
#
# MODELS:
#   - Paired Pre vs Post / multi-ISI: Value ~ Genotype * Factor + (1 | Animal) + (1 | Subject)
#     with interaction-gated emmeans post-hoc (BH-FDR) whenever interaction p < 0.05.
#   - Single value per cell (Delta, Stim Amp, Unitary): Value ~ Genotype + (1 | Animal).
#
# OUTPUTS:
#   - paper_data/Paper_Revision_data/Stats_Results_Revision_LME_ANOVA.csv
#   - paper_data/Paper_Revision_data/Stats_Results_Revision_LME_PostHoc.csv
#   - paper_data/Stim_Amplitudes_LME_Stats.csv
#   - paper_data/Stats_Results_Supplemental_Figure_3.csv
################################################################################

source(if (file.exists("R_scripts/lme_helpers.R")) "R_scripts/lme_helpers.R" else "lme_helpers.R")

cat("\n==============================================================================\n")
cat("REVISION & SUPPLEMENTAL FIGURES LME STATISTICS\n")
cat("==============================================================================\n\n")

orig_root <- get_data_root()
rev_root  <- get_data_root("Paper_Revision_data")

anova_rows <- list()
ph_rows    <- list()

add_1way <- function(section, metric, pathway, df, val_col) {
  df$Animal <- derive_animal(df$Cell_ID)
  r <- fit_lme_animal(df, val_col)
  if (is.na(r$p_value)) {
    cat(sprintf("  [%s] %s (%s): skipped (%s)\n", section, metric, pathway, r$note))
    return(invisible(NULL))
  }
  cat(sprintf("  [%s] %-36s | %-10s: %s, p=%.4g (%s) [WT n=%d/%d, I80T n=%d/%d]%s\n",
              section, metric, pathway, r$stat_str, r$p_value, r$significance,
              r$n_wt, r$anim_wt, r$n_mut, r$anim_mut,
              if (isTRUE(r$singular)) " [singular]" else ""))
  anova_rows[[length(anova_rows) + 1]] <<- tibble(
    Section = section, Metric = metric, Pathway = pathway, Effect = "Genotype",
    NumDF = r$num_df, DenDF = r$den_df, F_value = r$f_value, P_Value = r$p_value,
    Significance = r$significance, Stat_Str = r$stat_str,
    Model_Type = r$test, Singular = r$singular,
    WT_Mean = r$mean_wt, WT_SEM = r$sem_wt, WT_N = r$n_wt, WT_N_Animals = r$anim_wt,
    I80T_Mean = r$mean_mut, I80T_SEM = r$sem_mut, I80T_N = r$n_mut, I80T_N_Animals = r$anim_mut
  )
}

add_paired_2way <- function(section, metric, pathway, df, pre_col, post_col,
                            pre_lbl = "Before", post_lbl = "After") {
  ok <- df %>%
    mutate(Subject = as.character(Cell_ID), Animal = derive_animal(Cell_ID),
           Genotype = factor(std_genotype(Genotype), levels = c("WT", "GNB1"))) %>%
    filter(!is.na(.data[[pre_col]]), !is.na(.data[[post_col]]), !is.na(Genotype))
  if (nrow(ok) < 4 || nlevels(droplevels(ok$Genotype)) < 2) return(invisible(NULL))

  long_df <- bind_rows(
    ok %>% transmute(Subject, Animal, Genotype,
                     Condition = factor(pre_lbl, levels = c(pre_lbl, post_lbl)),
                     Value = as.numeric(.data[[pre_col]])),
    ok %>% transmute(Subject, Animal, Genotype,
                     Condition = factor(post_lbl, levels = c(pre_lbl, post_lbl)),
                     Value = as.numeric(.data[[post_col]]))
  )
  res <- fit_lme_2way(long_df, "Value", "Genotype", "Condition",
                      animal_col = "Animal", subject_col = "Subject",
                      repeated = TRUE, posthoc_adjust = "BH")
  if (nrow(res$anova) == 0) return(invisible(NULL))

  wt_ok  <- ok %>% filter(Genotype == "WT")
  mut_ok <- ok %>% filter(Genotype == "GNB1")
  anova_rows[[length(anova_rows) + 1]] <<- res$anova %>%
    mutate(Section = section, Metric = metric, Pathway = pathway,
           WT_Mean = mean(wt_ok[[pre_col]]), WT_SEM = sd(wt_ok[[pre_col]])/sqrt(nrow(wt_ok)),
           WT_N = nrow(wt_ok), WT_N_Animals = n_distinct(wt_ok$Animal),
           I80T_Mean = mean(mut_ok[[pre_col]]), I80T_SEM = sd(mut_ok[[pre_col]])/sqrt(nrow(mut_ok)),
           I80T_N = nrow(mut_ok), I80T_N_Animals = n_distinct(mut_ok$Animal),
           .before = 1)
  int_r <- res$anova %>% filter(Effect == "Genotype:Condition")
  cond_r <- res$anova %>% filter(Effect == "Condition")
  cat(sprintf("  [%s] %-36s | %-10s | Cond p=%.4g (%s) | G×C: %s p=%.4g (%s)\n",
              section, metric, pathway,
              cond_r$P_Value[1], cond_r$Significance[1],
              int_r$Stat_Str[1], int_r$P_Value[1], int_r$Significance[1]))
  if (nrow(res$posthoc) > 0) {
    ph_rows[[length(ph_rows) + 1]] <<- res$posthoc %>%
      mutate(Section = section, Metric = metric, Pathway = pathway, .before = 1)
    for (i in seq_len(nrow(res$posthoc))) {
      p <- res$posthoc[i, ]
      cat(sprintf("      -> Post-hoc [%s | %s]: %s, p_adj=%.4g (%s)\n",
                  p$Direction, p$Stratum, p$Stat_Str, p$p_adjusted, p$Significance))
    }
  }
}

# ==============================================================================
# 1. TERTIAPIN-Q (Figure 9: Plateau, Unitary GABAB, Rin)
# ==============================================================================
cat("--- 1. Tertiapin-Q (Figure 9) ---\n")
rev_plat <- read.csv(file.path(rev_root, "Plateau_data", "Plateau_Delta_GIRK.csv"), stringsAsFactors = FALSE)
sub_tp <- rev_plat %>% filter(Drug == "Tertiapin-Q", Pathway == "Both")
add_paired_2way("Figure 9 (Tertiapin-Q)", "Plateau Area (Pre vs Post)", "Both", sub_tp, "Pre_Area", "Post_Area")
add_1way("Figure 9 (Tertiapin-Q)", "Delta Plateau Area", "Both", sub_tp, "Delta_Area")

rev_uni <- read.csv(file.path(rev_root, "gabab_analysis", "GIRK_Unitary_GABAB_Deltas.csv"), stringsAsFactors = FALSE) %>%
  mutate(Pre_abs = abs(Pre_GABAB_Area), Post_abs = abs(Post_GABAB_Area), Delta_abs = Post_abs - Pre_abs)
for (pw in c("Perforant", "Schaffer")) {
  sub_tu <- rev_uni %>% filter(Drug == "Tertiapin-Q", Pathway == pw)
  add_paired_2way("Figure 9 (Tertiapin-Q)", "Unitary |GABAB Area| (Pre vs Post)", pw, sub_tu, "Pre_abs", "Post_abs")
  add_1way("Figure 9 (Tertiapin-Q)", "Delta Unitary |GABAB Area|", pw, sub_tu, "Delta_abs")
  add_1way("Figure 9 (Tertiapin-Q)", "Delta Unitary GABAB Area (signed)", pw, sub_tu, "Delta_GABAB_Area")
}

tert_rin_path <- file.path(rev_root, "Physiology_Analysis", "Tertiapin_Rin.csv")
if (file.exists(tert_rin_path)) {
  df_tr <- read.csv(tert_rin_path, stringsAsFactors = FALSE)
  add_paired_2way("Figure 9 (Tertiapin-Q)", "Input Resistance (Gab vs Gab+Tert)", "N/A",
                  df_tr, "Gabazine_Rin", "Tertiapin_Rin", "Gabazine", "Gabazine+Tertiapin")
  add_1way("Figure 9 (Tertiapin-Q)", "Delta Input Resistance (Tertiapin-Q)", "N/A", df_tr, "Delta_Rin")
}

# ==============================================================================
# 2. ML297 INPUT RESISTANCE & Vm (Supp Fig S1)
# ==============================================================================
cat("\n--- 2. ML297 Input Resistance & Vm (Supp Fig S1) ---\n")
ml_rin_path <- file.path(rev_root, "Physiology_Analysis", "ML297_Rin_Vm.csv")
if (file.exists(ml_rin_path)) {
  df_ml <- read.csv(ml_rin_path, stringsAsFactors = FALSE)
  add_paired_2way("Supp Fig S1 (ML297 Rin/Vm)", "Input Resistance (Pre vs Post ML297)", "N/A",
                  df_ml, "Rin_Pre", "Rin_Post", "Before", "After_ML297")
  add_1way("Supp Fig S1 (ML297 Rin/Vm)", "Delta Input Resistance (ML297)", "N/A", df_ml, "Delta_Rin")
  add_1way("Supp Fig S1 (ML297 Rin/Vm)", "Percent Delta Input Resistance (ML297)", "N/A", df_ml, "Pct_dRin")
  add_paired_2way("Supp Fig S1 (ML297 Rin/Vm)", "Resting Vm (Pre vs Post ML297)", "N/A",
                  df_ml, "Vm_Pre", "Vm_Post", "Before", "After_ML297")
  add_1way("Supp Fig S1 (ML297 Rin/Vm)", "Delta Vm (ML297)", "N/A", df_ml, "Delta_Vm")
}

# ==============================================================================
# 3. ETX: ORIGINAL, REVISION, AND COMBINED (Supp Fig S3)
# ==============================================================================
cat("\n--- 3. ETX Original, Revision, Combined (Supp Fig S3) ---\n")
orig_plat <- read.csv(file.path(orig_root, "Plateau_data", "Plateau_Delta_GIRK.csv"), stringsAsFactors = FALSE)
etx_orig <- orig_plat %>% filter(Drug == "ETX", Pathway == "Both") %>% mutate(Cohort = "Original")
etx_rev  <- rev_plat  %>% filter(Drug == "ETX", Pathway == "Both") %>% mutate(Cohort = "Revision")
etx_comb <- bind_rows(etx_orig, etx_rev)

add_paired_2way("Supp Fig S3 (ETX Original)", "Plateau Area (Pre vs Post ETX)", "Both", etx_orig, "Pre_Area", "Post_Area")
add_1way("Supp Fig S3 (ETX Original)", "Delta Plateau Area (ETX)", "Both", etx_orig, "Delta_Area")

add_paired_2way("Supp Fig S3 (ETX Revision)", "Plateau Area (Pre vs Post ETX)", "Both", etx_rev, "Pre_Area", "Post_Area")
add_1way("Supp Fig S3 (ETX Revision)", "Delta Plateau Area (ETX)", "Both", etx_rev, "Delta_Area")

add_paired_2way("Supp Fig S3 (ETX Combined)", "Plateau Area (Pre vs Post ETX)", "Both", etx_comb, "Pre_Area", "Post_Area")
add_1way("Supp Fig S3 (ETX Combined)", "Delta Plateau Area (ETX)", "Both", etx_comb, "Delta_Area")

# Cohort reproducibility LME: Value ~ Cohort * Genotype + (1 | Animal)
etx_comb_a <- etx_comb %>% mutate(Animal = derive_animal(Cell_ID),
                                  Genotype = factor(std_genotype(Genotype), levels = c("WT", "GNB1")),
                                  Cohort = factor(Cohort, levels = c("Original", "Revision")))
for (col_c in c("Pre_Area", "Delta_Area")) {
  rc <- fit_lme_2way(etx_comb_a, col_c, "Genotype", "Cohort", animal_col = "Animal", repeated = FALSE)
  if (nrow(rc$anova) > 0) {
    anova_rows[[length(anova_rows) + 1]] <- rc$anova %>%
      mutate(Section = "Supp Fig S3 (ETX Cohort Check)", Metric = paste0("ETX ", col_c, " (Orig vs Rev)"),
             Pathway = "Both", .before = 1)
    cat(sprintf("  [ETX Cohort %s] Cohort p=%.4g | G×Cohort p=%.4g\n", col_c,
                rc$anova$P_Value[rc$anova$Effect == "Cohort"],
                rc$anova$P_Value[rc$anova$Effect == "Genotype:Cohort"]))
    if (nrow(rc$posthoc) > 0) {
      ph_rows[[length(ph_rows) + 1]] <- rc$posthoc %>%
        mutate(Section = "Supp Fig S3 (ETX Cohort Check)", Metric = paste0("ETX ", col_c), Pathway = "Both", .before = 1)
    }
  }
}

# ETX Unitary GABAB Combined
orig_uni <- read.csv(file.path(orig_root, "Plateau_data", "GIRK_Unitary_GABAB_Deltas.csv"), stringsAsFactors = FALSE) %>%
  mutate(Pre_abs = abs(Pre_GABAB_Area), Post_abs = abs(Post_GABAB_Area), Delta_abs = Post_abs - Pre_abs)
for (pw in c("Perforant", "Schaffer")) {
  eu_comb <- bind_rows(
    orig_uni %>% filter(Drug == "ETX", Pathway == pw),
    rev_uni  %>% filter(Drug == "ETX", Pathway == pw)
  )
  add_paired_2way("Supp Fig S3 (ETX Combined)", "Unitary |GABAB Area| (Pre vs Post ETX)", pw, eu_comb, "Pre_abs", "Post_abs")
  add_1way("Supp Fig S3 (ETX Combined)", "Delta Unitary |GABAB Area| (ETX)", pw, eu_comb, "Delta_abs")
}

# ==============================================================================
# 4. STIMULATION AMPLITUDES (Supplemental Figure 9 — Figures 5–8 Analyzed Cells Only)
# ==============================================================================
cat("\n--- 4. Stimulation Amplitudes (Supp Fig 9, Figures 5–8 Cells Only, LME: (1 | Animal)) ---\n")
mdf <- read.csv(get_master_df_path(), stringsAsFactors = FALSE, check.names = FALSE)
mdf$Cell_ID <- trimws(as.character(mdf$Cell_ID))
mdf <- mdf[!duplicated(mdf$Cell_ID), ]

# Recover pathway-specific stim amp from named column OR channel_1 / channel_2 fallback
extract_pw_amp <- function(df_m, named_col, kw) {
  out <- suppressWarnings(as.numeric(df_m[[named_col]]))
  for (i in c(1, 2)) {
    lbl_col <- paste0("channel_", i, "_label")
    amp_col <- paste0("channel_", i, "_amp")
    if (lbl_col %in% names(df_m) && amp_col %in% names(df_m)) {
      hit <- is.na(out) & grepl(kw, as.character(df_m[[lbl_col]]), ignore.case = TRUE)
      out[hit] <- suppressWarnings(as.numeric(df_m[[amp_col]][hit]))
    }
  }
  out
}
mdf$Amp_ECIII     <- extract_pw_amp(mdf, "Perforant_Stim_Amp", "perforant")
mdf$Amp_CA3Apical <- extract_pw_amp(mdf, "Schaffer_Stim_Amp", "schaffer")
mdf$Amp_CA3Basal  <- extract_pw_amp(mdf, "Stratum_Oriens_Stim_Amp", "oriens")

ei_orig <- read.csv(file.path(orig_root, "E_I_data", "E_I_amplitudes.csv"), stringsAsFactors = FALSE)
ei_orig$Cell_ID <- trimws(as.character(ei_orig$Cell_ID))
ei_valid <- ei_orig[!is.na(ei_orig$Gabazine_Amplitude), ]

plat_orig <- read.csv(file.path(orig_root, "Plateau_data", "Plateau_data.csv"), stringsAsFactors = FALSE)
plat_orig$Cell_ID <- trimws(as.character(plat_orig$Cell_ID))
f8_both_cells <- unique(plat_orig$Cell_ID[plat_orig$Condition %in% c("Gabazine_Only", "Before_ML297", "Before_ETX") &
                                          plat_orig$Pathway == "Both"])

c_eciii  <- unique(c(ei_valid$Cell_ID[ei_valid$Pathway == "Perforant"], f8_both_cells))
c_apical <- unique(c(ei_valid$Cell_ID[ei_valid$Pathway == "Schaffer"], f8_both_cells))
c_basal  <- unique(ei_valid$Cell_ID[ei_valid$Pathway == "Basal_Stratum_Oriens"])

build_stim_df <- function(cell_ids, amp_col, pw_label, cohort_label) {
  sub <- mdf[mdf$Cell_ID %in% cell_ids, , drop = FALSE]
  tibble(
    Cell_ID = sub$Cell_ID,
    Animal = derive_animal(sub$Cell_ID),
    Genotype = std_genotype(sub$Genotype),
    Pathway = pw_label,
    Cohort = cohort_label,
    Stim_Amp_mA = sub[[amp_col]],
    In_Figs5_7 = sub$Cell_ID %in% unique(ei_valid$Cell_ID),
    In_Fig8 = sub$Cell_ID %in% f8_both_cells
  ) %>% filter(!is.na(Stim_Amp_mA), Genotype %in% c("WT", "GNB1"))
}

stim_f58_all <- bind_rows(
  build_stim_df(c_eciii,  "Amp_ECIII",     "ECIII (Perforant)",       "Figures 5–8"),
  build_stim_df(c_apical, "Amp_CA3Apical", "CA3 Apical (Schaffer)",   "Figures 5–8"),
  build_stim_df(c_basal,  "Amp_CA3Basal",  "CA3 Basal (Stratum Oriens)", "Figures 5–7")
)
write.csv(stim_f58_all, file.path(orig_root, "Stim_Amplitudes_Figs5_8_Data.csv"), row.names = FALSE)

stim_f8_only <- bind_rows(
  build_stim_df(f8_both_cells, "Amp_ECIII",     "ECIII (Perforant)",     "Figure 8"),
  build_stim_df(f8_both_cells, "Amp_CA3Apical", "CA3 Apical (Schaffer)", "Figure 8")
)

stim_specs <- list(
  list(df = stim_f58_all %>% filter(Pathway == "ECIII (Perforant)"),          col = "Perforant_Stim_Amp",      lbl = "ECIII (Perforant) Stimulus Amplitude (mA) [Figs 5–8]",        pw = "ECIII (Perforant)",          cohort = "Figures 5–8"),
  list(df = stim_f58_all %>% filter(Pathway == "CA3 Apical (Schaffer)"),      col = "Schaffer_Stim_Amp",       lbl = "CA3 Apical (Schaffer) Stimulus Amplitude (mA) [Figs 5–8]",    pw = "CA3 Apical (Schaffer)",      cohort = "Figures 5–8"),
  list(df = stim_f58_all %>% filter(Pathway == "CA3 Basal (Stratum Oriens)"), col = "Stratum_Oriens_Stim_Amp", lbl = "CA3 Basal (Stratum Oriens) Stimulus Amplitude (mA) [Figs 5–7]", pw = "CA3 Basal (Stratum Oriens)", cohort = "Figures 5–7"),
  list(df = stim_f8_only %>% filter(Pathway == "ECIII (Perforant)"),          col = "Fig8_Perforant_Stim_Amp", lbl = "ECIII (Perforant) Stimulus Amplitude (mA) [Fig 8 Plateaus]",  pw = "ECIII (Perforant)",          cohort = "Figure 8"),
  list(df = stim_f8_only %>% filter(Pathway == "CA3 Apical (Schaffer)"),      col = "Fig8_Schaffer_Stim_Amp",  lbl = "CA3 Apical (Schaffer) Stimulus Amplitude (mA) [Fig 8 Plateaus]", pw = "CA3 Apical (Schaffer)",   cohort = "Figure 8")
)
stim_rows <- list()
for (sp in stim_specs) {
  sub <- sp$df
  r <- fit_lme_animal(sub, "Stim_Amp_mA")
  if (!is.na(r$p_value)) {
    add_1way("Supplemental Figure 9 (Stim Amplitudes)", sp$lbl, sp$pw, sub, "Stim_Amp_mA")
    stim_rows[[length(stim_rows) + 1]] <- tibble(
      Column = sp$col, Cohort = sp$cohort, Metric = sp$lbl, Pathway = sp$pw,
      WT_Mean = r$mean_wt, WT_SEM = r$sem_wt, WT_N = r$n_wt, WT_N_Animals = r$anim_wt,
      I80T_Mean = r$mean_mut, I80T_SEM = r$sem_mut, I80T_N = r$n_mut, I80T_N_Animals = r$anim_mut,
      Test_Used = r$test, Statistic = r$stat_str,
      Degrees_of_Freedom = sprintf("%d,%.1f", as.integer(round(r$num_df)), r$den_df),
      P_Value = r$p_value, Significance = r$significance, Singular = r$singular
    )
  }
}

# Also run 2-way LME across the 3 pathways: Stim_Amp_mA ~ Genotype * Pathway + (1 | Animal)
stim_2way_df <- stim_f58_all %>%
  mutate(Genotype = factor(Genotype, levels = c("WT", "GNB1")),
         Pathway = factor(Pathway, levels = c("ECIII (Perforant)", "CA3 Apical (Schaffer)", "CA3 Basal (Stratum Oriens)")))
r_2w <- fit_lme_2way(stim_2way_df, "Stim_Amp_mA", "Genotype", "Pathway", animal_col = "Animal", repeated = FALSE)
if (nrow(r_2w$anova) > 0) {
  anova_rows[[length(anova_rows) + 1]] <- r_2w$anova %>%
    mutate(Section = "Supplemental Figure 9 (Stim Amplitudes)", Metric = "Stimulus Amplitude across Pathways (mA)", Pathway = "All 3 Pathways", .before = 1)
  cat("  [Supp Fig 9 2-way LME] Genotype*Pathway:\n")
  for (i in seq_len(nrow(r_2w$anova))) {
    cat(sprintf("    %-20s | %s | p=%.4g (%s)\n", r_2w$anova$Effect[i], r_2w$anova$Stat_Str[i], r_2w$anova$P_Value[i], r_2w$anova$Significance[i]))
  }
}

if (length(stim_rows) > 0) {
  write.csv(bind_rows(stim_rows), file.path(orig_root, "Stim_Amplitudes_LME_Stats.csv"), row.names = FALSE)
  cat("✓ Saved Stimulation Amplitudes LME stats to:", file.path(orig_root, "Stim_Amplitudes_LME_Stats.csv"), "\n")
}

# ==============================================================================
# 5. REVISION E:I (R3 Unitary & R5 Frequency-Dependent)
# ==============================================================================
cat("\n--- 5. Revision E:I (R3 Unitary & R5 Frequency-Dependent) ---\n")
rev_ei_path <- file.path(rev_root, "E_I_data", "E_I_amplitudes.csv")
if (file.exists(rev_ei_path)) {
  rev_ei <- read.csv(rev_ei_path, stringsAsFactors = FALSE, check.names = FALSE) %>%
    mutate(Subject = as.character(Cell_ID), Animal = derive_animal(Cell_ID),
           Genotype = factor(std_genotype(Genotype), levels = c("WT", "GNB1")))

  # R3: ISI = 300 ms
  r3 <- rev_ei %>% filter(ISI == 300)
  for (pw in c("Perforant", "Schaffer")) {
    sub <- r3 %>% filter(Pathway == pw)
    if (nrow(sub) < 4) next
    add_paired_2way("Rev R3 (Unitary E:I)", "EPSP Amp (Control vs Gabazine)", pw, sub, "Control_Amplitude", "Gabazine_Amplitude", "Control", "Gabazine")
    if ("Gabazine + Tertiapin_Amplitude" %in% names(sub)) {
      add_paired_2way("Rev R3 (Unitary E:I)", "EPSP Amp (Gabazine vs Gab+Tert)", pw, sub, "Gabazine_Amplitude", "Gabazine + Tertiapin_Amplitude", "Gabazine", "Gab+Tert")
    }
    sub$Abs_GABAA <- abs(sub$Estimated_Inhibition_Amplitude)
    sub$Abs_GABAB <- abs(sub$GABAB_Area)
    add_1way("Rev R3 (Unitary E:I)", "Est. GABAA Inhibition (mV)", pw, sub, "Abs_GABAA")
    add_1way("Rev R3 (Unitary E:I)", "Unitary |GABAB Area| (mV·s)", pw, sub, "Abs_GABAB")
  }

  # R5: Frequency-dependent across ISIs (300, 100, 50, 25, 10)
  r5 <- rev_ei %>% filter(ISI %in% c(300, 100, 50, 25, 10)) %>%
    mutate(ISI_Time = factor(paste0("ISI", ISI), levels = c("ISI300", "ISI100", "ISI50", "ISI25", "ISI10")),
           Abs_GABAA = abs(Estimated_Inhibition_Amplitude),
           Abs_GABAB = abs(GABAB_Area))
  r5_metrics <- list(
    list(col = "Gabazine_Amplitude", lbl = "R5 EPSP Amplitude (Gabazine)"),
    list(col = "Abs_GABAA",          lbl = "R5 Est. GABAA Inhibition"),
    list(col = "Abs_GABAB",          lbl = "R5 |GABAB Area|"),
    list(col = "Control_Amplitude",  lbl = "R5 Control PSP Amplitude")
  )
  for (m in r5_metrics) {
    for (pw in c("Perforant", "Schaffer")) {
      sub <- r5 %>% filter(Pathway == pw, !is.na(.data[[m$col]]))
      res <- fit_lme_2way(sub, m$col, "Genotype", "ISI_Time", animal_col = "Animal",
                          subject_col = "Subject", repeated = TRUE, posthoc_adjust = "BH")
      if (nrow(res$anova) > 0) {
        anova_rows[[length(anova_rows) + 1]] <- res$anova %>%
          mutate(Section = "Rev R5 (Freq-Dep E:I)", Metric = m$lbl, Pathway = pw, .before = 1)
        if (nrow(res$posthoc) > 0) {
          ph_rows[[length(ph_rows) + 1]] <- res$posthoc %>%
            mutate(Section = "Rev R5 (Freq-Dep E:I)", Metric = m$lbl, Pathway = pw, .before = 1)
        }
      }
    }
  }
}

# ==============================================================================
# 5b. PAIRED-PULSE RATIO (Supp Fig S5: PPR ~ Genotype + (1 | Animal))
# ==============================================================================
ppr_path <- file.path(orig_root, "PPR_data", "PPR_amplitudes.csv")
if (file.exists(ppr_path)) {
  cat("\n--- 5b. Paired-Pulse Ratio (Supp Fig S5, LME: (1 | Animal)) ---\n")
  df_ppr <- read.csv(ppr_path, stringsAsFactors = FALSE)
  for (pw_pat in c("Perforant", "Schaffer")) {
    sub <- df_ppr %>% filter(grepl(pw_pat, Channel_Label, ignore.case = TRUE))
    if (nrow(sub) >= 4) {
      add_1way("Supp Fig S5 (PPR)", "Paired-Pulse Ratio (PPR)", pw_pat, sub, "PPR")
    }
  }
}

# ==============================================================================
# 6. SUPPLEMENTAL FIGURE 3: GNB1 PROTEIN LEVELS (Western blot, N=3 mice/group -> LM)
# ==============================================================================
cat("\n--- 6. Supplemental Figure 3: Hippocampal GNB1 Protein Levels (1 obs/mouse LM) ---\n")
prot_path <- file.path(orig_root, "GNB1_Protein_Levels_Hippocampus.csv")
if (file.exists(prot_path)) {
  df_pr <- read.csv(prot_path, stringsAsFactors = FALSE, check.names = FALSE)
  wt_abs <- as.numeric(unlist(df_pr[, c("WT GNB1 Absolute Protein Signal Rep 1",
                                        "WT GNB1 Absolute Protein Signal Rep 2",
                                        "WT GNB1 Absolute Protein Signal Rep 3")]))
  wt_abs <- wt_abs[!is.na(wt_abs)]
  mut_abs <- as.numeric(unlist(df_pr[, c("I80T/+ GNB1 Absolute Protein Signal Rep 1",
                                         "I80T/+ GNB1 Absolute Protein Signal Rep 2",
                                         "I80T/+ GNB1 Absolute Protein Signal Rep 3")]))
  mut_abs <- mut_abs[!is.na(mut_abs)]
  wt_m <- mean(wt_abs)
  df_abs <- tibble(Genotype = c(rep("WT", length(wt_abs)), rep("GNB1", length(mut_abs))),
                   Val = c(wt_abs, mut_abs))
  df_rel <- tibble(Genotype = df_abs$Genotype, Val = df_abs$Val / wt_m)
  r_abs <- fit_lm_1way(df_abs, "Val")
  r_rel <- fit_lm_1way(df_rel, "Val")
  supp3_out <- tibble(
    Figure_Panel = c("Supp Fig 3 (Top)", "Supp Fig 3 (Bottom)"),
    Comparison = c("Absolute Protein Levels: WT vs I80T", "Relative Protein Levels: WT vs I80T"),
    Test_Used = c(r_abs$test, r_rel$test),
    Statistic = c(r_abs$stat_str, r_rel$stat_str),
    Degrees_of_Freedom = c(sprintf("%d,%d", as.integer(r_abs$num_df), as.integer(r_abs$den_df)),
                           sprintf("%d,%d", as.integer(r_rel$num_df), as.integer(r_rel$den_df))),
    P_Value = c(r_abs$p_value, r_rel$p_value),
    Significance = c(r_abs$significance, r_rel$significance)
  )
  write.csv(supp3_out, file.path(orig_root, "LME_Stats_Supplemental_Figure_3.csv"), row.names = FALSE)
  cat(sprintf("  [Protein] Abs: %s p=%.4g | Rel: %s p=%.4g\n",
              r_abs$stat_str, r_abs$p_value, r_rel$stat_str, r_rel$p_value))
}

# ==============================================================================
# 7. SUPPLEMENTAL FIGURE 10: CGP 55845 VALIDATION OF UNITARY GABAB IPSP (WT)
# ==============================================================================
cat("\n--- 7. Supplemental Figure 10: CGP Validation of Unitary GABAB Area (WT) ---\n")
cgp_path <- file.path(rev_root, "gabab_analysis", "CGP_GABAB_Validation.csv")
if (file.exists(cgp_path)) {
  df_cgp <- read.csv(cgp_path, stringsAsFactors = FALSE)
  cgp_stats_rows <- list()
  for (pw in c("Perforant", "Schaffer")) {
    sub <- df_cgp %>% filter(Pathway == pw)
    if (nrow(sub) < 3) next
    pw_lbl <- ifelse(pw == "Perforant", "ECIII (Perforant)", "CA3 Apical (Schaffer)")

    # Paired within-cell change model preserving exact cell pairing + animal nesting:
    #   Delta_Abs ~ 1 + (1 | Animal)  (Satterthwaite df; avoids singular Subject collapse)
    sub$Delta_Abs <- abs(sub$Post_GABAB_Area) - abs(sub$Pre_GABAB_Area)
    sub$Animal_F  <- as.factor(sub$Animal)
    fit_c <- suppressMessages(lmer(Delta_Abs ~ 1 + (1 | Animal_F), data = sub, REML = TRUE))
    is_s  <- isSingular(fit_c)
    cf_c  <- summary(fit_c)$coefficients
    t_val <- as.numeric(cf_c[1, "t value"])
    t_df  <- as.numeric(cf_c[1, "df"])
    p_lme <- as.numeric(cf_c[1, "Pr(>|t|)"])
    f_val <- t_val^2
    num_df <- 1
    den_df <- t_df

    pt <- t.test(abs(sub$Pre_GABAB_Area), abs(sub$Post_GABAB_Area), paired = TRUE)
    wx <- suppressWarnings(wilcox.test(abs(sub$Pre_GABAB_Area), abs(sub$Post_GABAB_Area), paired = TRUE, exact = TRUE))
    n_cells <- nrow(sub)
    n_mice  <- length(unique(sub$Animal))

    cgp_stats_rows[[length(cgp_stats_rows) + 1]] <- tibble(
      Pathway = pw, Pathway_Label = pw_lbl,
      N_Cells = n_cells, N_Animals = n_mice,
      Pre_Mean_Abs = mean(abs(sub$Pre_GABAB_Area)), Pre_SEM_Abs = sd(abs(sub$Pre_GABAB_Area)) / sqrt(n_cells),
      Post_Mean_Abs = mean(abs(sub$Post_GABAB_Area)), Post_SEM_Abs = sd(abs(sub$Post_GABAB_Area)) / sqrt(n_cells),
      Pre_Mean_Signed = mean(sub$Pre_GABAB_Area), Pre_SEM_Signed = sd(sub$Pre_GABAB_Area) / sqrt(n_cells),
      Post_Mean_Signed = mean(sub$Post_GABAB_Area), Post_SEM_Signed = sd(sub$Post_GABAB_Area) / sqrt(n_cells),
      Delta_Mean_Abs = mean(sub$Delta_Abs),
      Delta_SEM_Abs = sd(sub$Delta_Abs) / sqrt(n_cells),
      Pct_Reduction_Mean = mean(sub$Pct_Reduction, na.rm = TRUE),
      Pct_Reduction_SEM = sd(sub$Pct_Reduction, na.rm = TRUE) / sqrt(n_cells),
      LME_Model = "Paired LME Delta ~ 1 + (1 | Animal)",
      LME_F = f_val, LME_NumDF = num_df, LME_DenDF = den_df,
      LME_t = t_val, LME_t_df = t_df,
      LME_Stat_Str = fmt_t_stat(t_val, t_df),
      LME_F_Str = fmt_f_stat(f_val, num_df, den_df),
      LME_P_Value = p_lme, LME_Significance = sig_stars(p_lme),
      Singular = is_s,
      Paired_t = as.numeric(pt$statistic), Paired_t_df = as.numeric(pt$parameter), Paired_t_P = pt$p.value,
      Wilcoxon_V = as.numeric(wx$statistic), Wilcoxon_P_Value = wx$p.value,
      Wilcoxon_Significance = sig_stars(wx$p.value)
    )

    anova_rows[[length(anova_rows) + 1]] <- tibble(
      Section = "Supplemental Figure 10 (CGP Validation)",
      Metric = "Unitary |GABAB Area| (Gabazine vs Gabazine + CGP)",
      Pathway = pw_lbl, Effect = "Condition (Paired Delta)",
      NumDF = num_df, DenDF = den_df, F_value = f_val, P_Value = p_lme,
      Significance = sig_stars(p_lme), Stat_Str = fmt_t_stat(t_val, t_df),
      Model_Type = "Paired LME Delta ~ 1 + (1 | Animal)", Singular = is_s,
      WT_Mean = mean(abs(sub$Pre_GABAB_Area)), WT_SEM = sd(abs(sub$Pre_GABAB_Area)) / sqrt(n_cells),
      WT_N = n_cells, WT_N_Animals = n_mice,
      I80T_Mean = mean(abs(sub$Post_GABAB_Area)), I80T_SEM = sd(abs(sub$Post_GABAB_Area)) / sqrt(n_cells),
      I80T_N = n_cells, I80T_N_Animals = n_mice
    )
    cat(sprintf("  [Supp Fig 10 CGP] %-22s: Pre=%.4f±%.4f -> Post=%.4f±%.4f | LME %s p=%.4g (%s) | Wilcoxon V=%.0f p=%.4g (%s) [n=%d/%d]%s\n",
                pw_lbl, mean(abs(sub$Pre_GABAB_Area)), sd(abs(sub$Pre_GABAB_Area))/sqrt(n_cells),
                mean(abs(sub$Post_GABAB_Area)), sd(abs(sub$Post_GABAB_Area))/sqrt(n_cells),
                fmt_t_stat(t_val, t_df), p_lme, sig_stars(p_lme),
                as.numeric(wx$statistic), wx$p.value, sig_stars(wx$p.value),
                n_cells, n_mice, ifelse(is_s, " [singular]", "")))
  }
  if (length(cgp_stats_rows) > 0) {
    cgp_stats_df <- bind_rows(cgp_stats_rows)
    write.csv(cgp_stats_df, file.path(rev_root, "Stats_Results_Supp10_CGP.csv"), row.names = FALSE)
    cat("✓ Saved Supp Fig 10 CGP stats to:", file.path(rev_root, "Stats_Results_Supp10_CGP.csv"), "\n")
  }
}

# Save combined Revision LME results
out_anova <- bind_rows(anova_rows)
write.csv(out_anova, file.path(rev_root, "Stats_Results_Revision_LME_ANOVA.csv"), row.names = FALSE)
cat("\n✓ Saved Revision LME ANOVA to:", file.path(rev_root, "Stats_Results_Revision_LME_ANOVA.csv"),
    "(", nrow(out_anova), "rows)\n")

if (length(ph_rows) > 0) {
  out_ph <- bind_rows(ph_rows)
  write.csv(out_ph, file.path(rev_root, "Stats_Results_Revision_LME_PostHoc.csv"), row.names = FALSE)
  cat("✓ Saved Revision LME Post-Hoc to:", file.path(rev_root, "Stats_Results_Revision_LME_PostHoc.csv"),
      "(", nrow(out_ph), "rows)\n")
}
cat("Done.\n")

