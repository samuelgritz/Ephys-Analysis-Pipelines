#!/usr/bin/env Rscript
################################################################################
# Figure_4_Unitary_EI_Stats.R
# Figure 4: Unitary E:I Breakdown Statistics (ISI = 300 ms)
#
# STATISTICAL MODEL (single value per cell per pathway):
#   metric ~ Genotype + (1 | Animal)
#   Type III ANOVA (lmerTest, Satterthwaite df).
#
# OUTPUT:
#   - paper_data/E_I_data/Stats_Results_Figure_4.csv
################################################################################

source(if (file.exists("R_scripts/lme_helpers.R")) "R_scripts/lme_helpers.R" else "lme_helpers.R")

cat("\n==============================================================================\n")
cat("FIGURE 4: UNITARY E:I BREAKDOWN LME STATISTICS (1 | Animal)\n")
cat("==============================================================================\n\n")

ei_dir <- get_data_root("E_I_data")
df_amp <- read.csv(file.path(ei_dir, "E_I_amplitudes.csv"), stringsAsFactors = FALSE)
df_uni <- df_amp %>% filter(ISI == 300) %>% mutate(Animal = derive_animal(Cell_ID))

metrics <- list(
  list(col = "Gabazine_Amplitude",             panel = "Fig 4C"),
  list(col = "Estimated_Inhibition_Amplitude", panel = "Fig 4D"),
  list(col = "GABAB_Area",                     panel = "Fig 4E")
)
pathways <- c("Perforant", "Schaffer", "Basal_Stratum_Oriens")

rows <- list()

for (m in metrics) {
  cat(sprintf("--- %s: %s ---\n", m$panel, m$col))
  for (pw in pathways) {
    sub <- df_uni %>% filter(Pathway == pw, !is.na(.data[[m$col]]))
    r <- fit_lme_animal(sub, m$col)
    df_s <- if (!is.na(r$num_df)) sprintf("%d,%.1f", as.integer(round(r$num_df)), r$den_df) else NA_character_
    cat(sprintf("  %-22s: %s, p = %.4g (%s) [WT n=%d/%d, GNB1 n=%d/%d]%s\n",
                pw, r$stat_str, r$p_value, r$significance,
                r$n_wt, r$anim_wt, r$n_mut, r$anim_mut,
                if (isTRUE(r$singular)) " [singular]" else ""))
    rows[[length(rows) + 1]] <- tibble(
      Figure_Panel = m$panel,
      Metric = m$col,
      Pathway = pw,
      Test_Used = r$test,
      Statistic = r$stat_str,
      F_Value = r$f_value,
      NumDF = r$num_df,
      DenDF = r$den_df,
      Degrees_of_Freedom = df_s,
      P_Value = r$p_value,
      Significance = r$significance,
      Mean_WT = r$mean_wt, SEM_WT = r$sem_wt, N_WT = r$n_wt, N_Animals_WT = r$anim_wt,
      Mean_GNB1 = r$mean_mut, SEM_GNB1 = r$sem_mut, N_GNB1 = r$n_mut, N_Animals_GNB1 = r$anim_mut,
      Singular = r$singular,
      Notes = r$note
    )
  }
}

out_df <- bind_rows(rows)
out_csv <- file.path(ei_dir, "LME_Stats_Figure_4.csv")
write.csv(out_df, out_csv, row.names = FALSE)
cat("\n✓ Saved Figure 4 LME stats to:", out_csv, "(", nrow(out_df), "rows)\nDone.\n")

