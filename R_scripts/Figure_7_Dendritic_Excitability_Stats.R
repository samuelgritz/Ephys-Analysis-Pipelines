#!/usr/bin/env Rscript
################################################################################
# Figure_7_Dendritic_Excitability_Stats.R
# Figure 7: Dendritic Excitability (Plateau Area & Supralinearity)
#
# STATISTICAL MODELS:
#   - Panel C (Plateau Area, single value per cell per pathway):
#       Plateau_Area ~ Genotype + (1 | Animal)
#   - Panel E (Supralinear Total AUC, single value per cell per pathway):
#       Total_AUC ~ Genotype + (1 | Animal)
#   - Panel F (Supralinear Peak Across Theta Cycles 1..5, repeated per cell):
#       Peak_Amplitude ~ Genotype * Cycle + (1 | Animal) + (1 | Subject)
#     with Type III ANOVA + interaction-gated emmeans post-hoc (BH-FDR across cycles).
#
# OUTPUTS:
#   - paper_data/Plateau_data/Stats_Results_Figure_7.csv
#   - paper_data/Plateau_data/LME_Figure_7_Cycles_ANOVA.csv
#   - paper_data/Plateau_data/LME_Figure_7_Cycles_PostHoc.csv
################################################################################

source(if (file.exists("R_scripts/lme_helpers.R")) "R_scripts/lme_helpers.R" else "lme_helpers.R")

cat("\n==============================================================================\n")
cat("FIGURE 7: DENDRITIC EXCITABILITY LME STATISTICS\n")
cat("==============================================================================\n\n")

plat_dir  <- get_data_root("Plateau_data")
supra_dir <- get_data_root("supralinearity")

rows <- list()
cycle_anova <- list()
cycle_ph <- list()

add_row <- function(panel, comp, r, df_override = NULL, note_override = NULL) {
  df_s <- if (!is.null(df_override)) df_override else if (!is.na(r$num_df)) sprintf("%d,%.1f", as.integer(round(r$num_df)), r$den_df) else NA_character_
  cat(sprintf("  [%s] %-44s: %s, p = %.4g (%s) [WT n=%d/%d, GNB1 n=%d/%d]%s\n",
              panel, comp, r$stat_str, r$p_value, r$significance,
              r$n_wt, r$anim_wt, r$n_mut, r$anim_mut,
              if (isTRUE(r$singular)) " [singular]" else ""))
  rows[[length(rows) + 1]] <<- tibble(
    Comparison = comp,
    Mean_WT = r$mean_wt, Mean_GNB1 = r$mean_mut,
    SEM_WT = r$sem_wt,   SEM_GNB1 = r$sem_mut,
    Figure_Panel = panel,
    Test_Used = r$test,
    Statistic = r$stat_str,
    Degrees_of_Freedom = df_s,
    P_Value = r$p_value,
    Significance = r$significance,
    N_WT = r$n_wt, N_GNB1 = r$n_mut,
    N_Animals_WT = r$anim_wt, N_Animals_GNB1 = r$anim_mut,
    Singular = r$singular,
    Notes = if (!is.null(note_override)) note_override else r$note
  )
}

# 1. Panel C: Plateau Area ~ Genotype + (1 | Animal)
plat_path <- file.path(plat_dir, "Plateau_data.csv")
if (file.exists(plat_path)) {
  cat("--- Panel C: Plateau Area (LME: (1 | Animal)) ---\n")
  df_p <- read.csv(plat_path, stringsAsFactors = FALSE) %>%
    mutate(Animal = derive_animal(Cell_ID))
  valid_conds <- c("Gabazine_Only", "Before_ML297", "Before_ETX")

  for (pw in c("Both", "Schaffer", "Perforant")) {
    sub <- df_p %>% filter(Condition %in% valid_conds, Pathway == pw, !is.na(Plateau_Area))
    r <- fit_lme_animal(sub, "Plateau_Area")
    add_row("Fig 7C", paste0("Plateau Area (", pw, "): WT vs GNB1"), r)
  }
}

# 2. Panel E: Supralinear Total AUC ~ Genotype + (1 | Animal)
supra_path <- file.path(supra_dir, "Supralinear_AUC_Total.csv")
if (file.exists(supra_path)) {
  cat("\n--- Panel E: Supralinear Total AUC (LME: (1 | Animal)) ---\n")
  df_s <- read.csv(supra_path, stringsAsFactors = FALSE) %>%
    mutate(Cell_ID = trimws(as.character(Cell_ID)), Animal = derive_animal(Cell_ID))

  mdf <- read.csv(get_master_df_path(), stringsAsFactors = FALSE, check.names = FALSE)
  mdf$Cell_ID <- trimws(as.character(mdf$Cell_ID))
  plateau_inc <- mdf$Cell_ID[grepl("plateau", as.character(mdf$Inclusion), ignore.case = TRUE)]
  sp_inc <- mdf$Cell_ID[grepl("plateau", as.character(mdf$Inclusion), ignore.case = TRUE) &
                        trimws(as.character(mdf$`Single Pathway Plateau Inclusion`)) == "Yes"]

  pw_map <- list(
    list(raw = "Both Pathways", lbl = "Both",  valid = plateau_inc),
    list(raw = "Schaffer",      lbl = "CA3",   valid = sp_inc),
    list(raw = "Perforant",     lbl = "ECIII", valid = sp_inc)
  )
  for (pm in pw_map) {
    sub <- df_s %>% filter(Pathway == pm$raw, Cell_ID %in% pm$valid, !is.na(Total_AUC))
    r <- fit_lme_animal(sub, "Total_AUC")
    add_row("Fig 7E", paste0("Supralinear Total AUC (", pm$lbl, "): WT vs GNB1"), r)
  }
}

# 3. Panel F: Supralinear Peak Across Theta Cycles ~ Genotype * Cycle + (1 | Animal) + (1 | Subject)
peaks_path <- file.path(supra_dir, "Supralinear_Peaks_Wide.csv")
if (file.exists(peaks_path)) {
  cat("\n--- Panel F: Supralinear Peak Across Cycles (LME: (1 | Animal) + (1 | Subject)) ---\n")
  df_pk <- read.csv(peaks_path, stringsAsFactors = FALSE) %>%
    mutate(Subject = trimws(as.character(Cell_ID)),
           Animal = derive_animal(Cell_ID),
           Genotype = factor(std_genotype(Genotype), levels = c("WT", "GNB1")))

  df_long <- df_pk %>%
    pivot_longer(cols = starts_with("Cycle_"), names_to = "Cycle", values_to = "Peak_Amplitude") %>%
    mutate(Cycle = factor(Cycle, levels = paste0("Cycle_", 1:5))) %>%
    filter(!is.na(Peak_Amplitude))

  pw_labels <- c("Schaffer" = "CA3", "Perforant" = "ECIII", "Both Pathways" = "Both")
  for (pw_raw in names(pw_labels)) {
    pw_lbl <- pw_labels[[pw_raw]]
    sub_l <- df_long %>% filter(Pathway == pw_raw)
    if (nrow(sub_l) < 10) next

    res_c <- fit_lme_2way(sub_l, "Peak_Amplitude", "Genotype", "Cycle",
                          animal_col = "Animal", subject_col = "Subject",
                          repeated = TRUE, posthoc_adjust = "BH")
    if (nrow(res_c$anova) > 0) {
      cycle_anova[[length(cycle_anova) + 1]] <- res_c$anova %>%
        mutate(Pathway = pw_lbl, Pathway_Raw = pw_raw, .before = 1)

      g_r <- res_c$anova %>% filter(Effect == "Genotype")
      i_r <- res_c$anova %>% filter(Effect == "Genotype:Cycle")
      cat(sprintf("  [%s] Cycles LME | Genotype: %s p=%.4g (%s) | G×Cycle: %s p=%.4g (%s)\n",
                  pw_lbl,
                  g_r$Stat_Str[1], g_r$P_Value[1], g_r$Significance[1],
                  i_r$Stat_Str[1], i_r$P_Value[1], i_r$Significance[1]))

      # Record omnibus ANOVA Genotype & Interaction rows
      wt_u <- sub_l %>% filter(Genotype == "WT")
      mut_u <- sub_l %>% filter(Genotype == "GNB1")
      for (eff_row in list(g_r, i_r)) {
        if (nrow(eff_row) == 1) {
          rows[[length(rows) + 1]] <- tibble(
            Comparison = paste0("Supralinear Cycles ANOVA (", pw_lbl, ") - ", eff_row$Effect),
            Mean_WT = mean(wt_u$Peak_Amplitude), Mean_GNB1 = mean(mut_u$Peak_Amplitude),
            SEM_WT = sd(wt_u$Peak_Amplitude)/sqrt(nrow(wt_u)),
            SEM_GNB1 = sd(mut_u$Peak_Amplitude)/sqrt(nrow(mut_u)),
            Figure_Panel = "Fig 7F (ANOVA)",
            Test_Used = eff_row$Model_Type,
            Statistic = eff_row$Stat_Str,
            Degrees_of_Freedom = sprintf("%d,%.1f", as.integer(round(eff_row$NumDF)), eff_row$DenDF),
            P_Value = eff_row$P_Value,
            Significance = eff_row$Significance,
            N_WT = n_distinct(wt_u$Subject), N_GNB1 = n_distinct(mut_u$Subject),
            N_Animals_WT = n_distinct(wt_u$Animal), N_Animals_GNB1 = n_distinct(mut_u$Animal),
            Singular = eff_row$Singular,
            Notes = "Peak_Amplitude ~ Genotype * Cycle + (1 | Animal) + (1 | Subject)"
          )
        }
      }

      # Interaction-gated emmeans post-hoc at each Cycle (BH-FDR across 5 cycles)
      if (nrow(res_c$posthoc) > 0) {
        g_ph <- res_c$posthoc %>% filter(Direction == "Genotype within Cycle")
        cycle_ph[[length(cycle_ph) + 1]] <- g_ph %>%
          mutate(Pathway = pw_lbl, Pathway_Raw = pw_raw, .before = 1)
        for (i in seq_len(nrow(g_ph))) {
          cyc_name <- g_ph$Stratum[i]
          cyc_num <- sub("Cycle_", "", cyc_name)
          sub_cyc <- sub_l %>% filter(Cycle == cyc_name)
          wt_c <- sub_cyc %>% filter(Genotype == "WT")
          mut_c <- sub_cyc %>% filter(Genotype == "GNB1")
          rows[[length(rows) + 1]] <- tibble(
            Comparison = sprintf("Cycle %s (%s): WT vs GNB1", cyc_num, pw_lbl),
            Mean_WT = mean(wt_c$Peak_Amplitude), Mean_GNB1 = mean(mut_c$Peak_Amplitude),
            SEM_WT = sd(wt_c$Peak_Amplitude)/sqrt(nrow(wt_c)),
            SEM_GNB1 = sd(mut_c$Peak_Amplitude)/sqrt(nrow(mut_c)),
            Figure_Panel = "Fig 7F",
            Test_Used = "LME emmeans post-hoc (BH-FDR, gated on G×Cycle)",
            Statistic = g_ph$Stat_Str[i],
            Degrees_of_Freedom = sprintf("%.1f", g_ph$df[i]),
            P_Value = g_ph$p_adjusted[i],
            Significance = g_ph$Significance[i],
            N_WT = nrow(wt_c), N_GNB1 = nrow(mut_c),
            N_Animals_WT = n_distinct(wt_c$Animal), N_Animals_GNB1 = n_distinct(mut_c$Animal),
            Singular = res_c$singular,
            Notes = sprintf("p_uncorr=%.4g; G×Cycle p=%.4g", g_ph$p_uncorrected[i], res_c$interaction_p)
          )
        }
      }
    }
  }
}

out_df <- bind_rows(rows)
out_csv <- file.path(plat_dir, "LME_Stats_Figure_7.csv")
write.csv(out_df, out_csv, row.names = FALSE)
cat("\n✓ Saved Figure 7 LME stats to:", out_csv, "(", nrow(out_df), "rows)\n")
if (length(cycle_anova) > 0) write.csv(bind_rows(cycle_anova), file.path(plat_dir, "LME_Figure_7_Cycles_ANOVA.csv"), row.names = FALSE)
if (length(cycle_ph) > 0) write.csv(bind_rows(cycle_ph), file.path(plat_dir, "LME_Figure_7_Cycles_PostHoc.csv"), row.names = FALSE)
cat("Done.\n")

