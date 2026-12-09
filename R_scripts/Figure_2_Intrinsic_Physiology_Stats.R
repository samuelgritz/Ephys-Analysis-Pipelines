#!/usr/bin/env Rscript
################################################################################
# Figure_2_Intrinsic_Physiology_Stats.R
# Figure 2: Intrinsic Membrane Properties, AP/AHP Metrics, and F-I Midpoint
#
# STATISTICAL MODEL (single value per cell):
#   metric ~ Genotype + (1 | Animal)
#   Type III ANOVA (lmerTest, Satterthwaite df).
#   (Note: Repeated-measures F-I curve and ISI adaptation curves are analyzed in
#    R_scripts/FI_ISI_Comprehensive_Stats.R with + (1 | Animal) + (1 | Subject).)
#
# OUTPUT:
#   - paper_data/Physiology_Analysis/Stats_Results_Figure_2.csv
################################################################################

source(if (file.exists("R_scripts/lme_helpers.R")) "R_scripts/lme_helpers.R" else "lme_helpers.R")

cat("\n==============================================================================\n")
cat("FIGURE 2: INTRINSIC PHYSIOLOGY & AP/AHP LME STATISTICS (1 | Animal)\n")
cat("==============================================================================\n\n")

phys_dir <- get_data_root("Physiology_Analysis")
fr_dir   <- get_data_root("Firing_Rate")

rows <- list()

run_metric <- function(panel, comp_name, df, col_name) {
  if (is.null(df) || !(col_name %in% names(df))) {
    cat(sprintf("  ⚠ Missing column '%s' for %s\n", col_name, comp_name))
    return()
  }
  df$Animal <- derive_animal(df$Cell_ID)
  r <- fit_lme_animal(df, col_name)
  df_s <- if (!is.na(r$num_df)) sprintf("%d,%.1f", as.integer(round(r$num_df)), r$den_df) else NA_character_
  cat(sprintf("  [%s] %-32s: %s, p = %.4g (%s) [WT n=%d/%d, GNB1 n=%d/%d]%s\n",
              panel, comp_name, r$stat_str, r$p_value, r$significance,
              r$n_wt, r$anim_wt, r$n_mut, r$anim_mut,
              if (isTRUE(r$singular)) " [singular]" else ""))
  rows[[length(rows) + 1]] <<- tibble(
    Figure_Panel = panel,
    Comparison = comp_name,
    Test_Used = r$test,
    Statistic = r$stat_str,
    F_Value = r$f_value,
    NumDF = r$num_df,
    DenDF = r$den_df,
    Degrees_of_Freedom = df_s,
    P_Value = r$p_value,
    Significance = r$significance,
    WT_Mean = r$mean_wt, WT_SEM = r$sem_wt, WT_N = r$n_wt, WT_N_Animals = r$anim_wt,
    GNB1_Mean = r$mean_mut, GNB1_SEM = r$sem_mut, GNB1_N = r$n_mut, GNB1_N_Animals = r$anim_mut,
    Singular = r$singular,
    Notes = r$note
  )
}

# Panel A: Intrinsic Properties
intr_path <- file.path(phys_dir, "Intrinsic_properties.csv")
if (file.exists(intr_path)) {
  df_intr <- read.csv(intr_path, stringsAsFactors = FALSE, check.names = FALSE)
  run_metric("Fig 2A", "Input Resistance",  df_intr, "Input_Resistance_MOhm")
  run_metric("Fig 2A", "Vm Rest",           df_intr, "Vm rest/start (mV)")
  run_metric("Fig 2A", "Access Resistance", df_intr, "Access Resistance (From Whole Cell V-Clamp)")
  run_metric("Fig 2A", "Voltage Sag",       df_intr, "Voltage_sag")
}

# Panels C & E: AP & AHP Properties
ap_path <- file.path(phys_dir, "combined_AP_AHP_rheobase_analysis.csv")
if (file.exists(ap_path)) {
  df_ap <- read.csv(ap_path, stringsAsFactors = FALSE, check.names = FALSE)
  run_metric("Fig 2C", "Rheobase",      df_ap, "Rheobase_Current")
  run_metric("Fig 2C", "AP Threshold",  df_ap, "AP_threshold")
  run_metric("Fig 2C", "AP Size",       df_ap, "AP_size")
  run_metric("Fig 2C", "AP Halfwidth",  df_ap, "AP_halfwidth")
  run_metric("Fig 2E", "AHP Amplitude", df_ap, "AHP_size")
  run_metric("Fig 2E", "AHP Decay",     df_ap, "decay_area")
}

# Panel F: F-I Curve Midpoint
fi_path <- file.path(fr_dir, "Sigmoid_Fit_Params.csv")
if (file.exists(fi_path)) {
  df_fi <- read.csv(fi_path, stringsAsFactors = FALSE, check.names = FALSE)
  mp_col <- if ("FI_Midpoint" %in% names(df_fi)) "FI_Midpoint" else "Midpoint"
  run_metric("Fig 2F", "F-I Curve Midpoint: WT vs GNB1", df_fi, mp_col)
}

out_df <- bind_rows(rows)
out_csv <- file.path(phys_dir, "LME_Stats_Figure_2.csv")
write.csv(out_df, out_csv, row.names = FALSE)
cat("\n✓ Saved Figure 2 LME stats to:", out_csv, "(", nrow(out_df), "rows)\nDone.\n")

