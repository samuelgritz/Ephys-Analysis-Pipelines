#!/usr/bin/env Rscript
################################################################################
# Figure_8_stats.R
# Figure 8: Original GIRK & GABAB Pharmacology Statistics (R / lmerTest LME)
#
# MODELS:
#   - Delta endpoints (single value per cell: Delta_Area, Delta_GABAB_Area,
#     Baclofen Voltage Change):
#       Delta ~ Genotype + (1 | Animal)
#   - Paired Before vs After drug (repeated measures per cell):
#       Value ~ Genotype * Condition + (1 | Animal) + (1 | Subject)
#     with interaction-gated emmeans post-hoc (Condition | Genotype and
#     Genotype | Condition) whenever Genotype:Condition p < 0.05.
#
# OUTPUTS:
#   - paper_data/Plateau_data/Stats_Results_Figure_8.csv (backward-compatible)
#   - paper_data/Plateau_data/LME_Detailed_Figure_8.csv  (full ANOVA + post-hoc)
################################################################################

source(if (file.exists("R_scripts/lme_helpers.R")) "R_scripts/lme_helpers.R" else "lme_helpers.R")

cat("\n==============================================================================\n")
cat("FIGURE 8: GIRK & BACLOFEN PHARMACOLOGY LME STATISTICS\n")
cat("==============================================================================\n\n")

data_root <- get_data_root()
compat_rows <- list()
detail_anova <- list()
detail_ph <- list()

add_compat <- function(drug, pathway, comparison, p_val, stat_str, test_type,
                       wt_mean = NA_real_, gnb1_mean = NA_real_,
                       sem_wt = NA_real_, sem_gnb1 = NA_real_,
                       wt_n = NA_real_, gnb1_n = NA_real_,
                       wt_anim = NA_real_, gnb1_anim = NA_real_,
                       df_str = NA_character_, singular = NA) {
  compat_rows[[length(compat_rows) + 1]] <<- tibble(
    Drug = drug, Pathway = pathway, Comparison = comparison,
    p_value = p_val, test_stat = stat_str, test_type = test_type,
    Significance = sig_stars(p_val),
    WT_mean = wt_mean, GNB1_mean = gnb1_mean,
    SEM_WT = sem_wt, SEM_GNB1 = sem_gnb1,
    WT_n = wt_n, GNB1_n = gnb1_n,
    WT_n_animals = wt_anim, GNB1_n_animals = gnb1_anim,
    Degrees_of_Freedom = df_str, Singular = singular
  )
}

run_paired_and_delta <- function(sub_df, drug, pathway, pre_col, post_col, delta_col, label_tag) {
  sub_df <- sub_df %>% mutate(
    Subject = as.character(Cell_ID),
    Animal = derive_animal(Cell_ID),
    Genotype = std_genotype(Genotype)
  )

  # 1. Delta LME: Delta ~ Genotype + (1 | Animal)
  d_res <- fit_lme_animal(sub_df, delta_col)
  if (!is.na(d_res$p_value)) {
    df_s <- sprintf("%d,%.1f", as.integer(round(d_res$num_df)), d_res$den_df)
    add_compat(drug, pathway, paste0("WT vs GNB1 (", label_tag, " Delta)"),
               d_res$p_value, d_res$stat_str, d_res$test,
               d_res$mean_wt, d_res$mean_mut, d_res$sem_wt, d_res$sem_mut,
               d_res$n_wt, d_res$n_mut, d_res$anim_wt, d_res$anim_mut,
               df_s, d_res$singular)
    detail_anova[[length(detail_anova) + 1]] <<- tibble(
      Drug = drug, Pathway = pathway, Analysis = paste0(label_tag, " Delta"),
      Effect = "Genotype", NumDF = d_res$num_df, DenDF = d_res$den_df,
      F_value = d_res$f_value, P_Value = d_res$p_value,
      Significance = d_res$significance, Stat_Str = d_res$stat_str,
      Model_Type = d_res$test, Singular = d_res$singular
    )
    cat(sprintf("  [Delta] %s | %s (%s): %s, p = %.4g (%s) [WT n=%d/%d, GNB1 n=%d/%d]\n",
                drug, pathway, label_tag, d_res$stat_str, d_res$p_value, d_res$significance,
                d_res$n_wt, d_res$anim_wt, d_res$n_mut, d_res$anim_mut))
  }

  # 2. Paired Before vs After LME: Value ~ Genotype * Condition + (1 | Animal) + (1 | Subject)
  if (pre_col %in% names(sub_df) && post_col %in% names(sub_df)) {
    paired_ok <- sub_df %>% filter(!is.na(.data[[pre_col]]), !is.na(.data[[post_col]]))
    long_df <- bind_rows(
      paired_ok %>% transmute(Subject, Animal, Genotype = factor(Genotype, levels = c("WT", "GNB1")),
                              Condition = factor("Before", levels = c("Before", "After")),
                              Value = as.numeric(.data[[pre_col]])),
      paired_ok %>% transmute(Subject, Animal, Genotype = factor(Genotype, levels = c("WT", "GNB1")),
                              Condition = factor("After", levels = c("Before", "After")),
                              Value = as.numeric(.data[[post_col]]))
    )
    p_res <- fit_lme_2way(long_df, "Value", "Genotype", "Condition",
                          animal_col = "Animal", subject_col = "Subject",
                          repeated = TRUE, posthoc_adjust = "BH")
    if (nrow(p_res$anova) > 0) {
      detail_anova[[length(detail_anova) + 1]] <<- p_res$anova %>%
        mutate(Drug = drug, Pathway = pathway, Analysis = paste0(label_tag, " Pre vs Post"), .before = 1)

      # Record Condition main effect + Genotype:Condition interaction rows in compat table
      cond_row <- p_res$anova %>% filter(Effect == "Condition")
      int_row <- p_res$anova %>% filter(Effect == "Genotype:Condition")
      wt_p <- paired_ok %>% filter(Genotype == "WT")
      mut_p <- paired_ok %>% filter(Genotype == "GNB1")
      if (nrow(cond_row) == 1) {
        add_compat(drug, pathway, paste0("Condition Main Effect (", label_tag, " Pre vs Post)"),
                   cond_row$P_Value, cond_row$Stat_Str, cond_row$Model_Type,
                   mean(wt_p[[pre_col]]), mean(mut_p[[pre_col]]),
                   sd(wt_p[[pre_col]])/sqrt(nrow(wt_p)), sd(mut_p[[pre_col]])/sqrt(nrow(mut_p)),
                   nrow(wt_p), nrow(mut_p),
                   length(unique(wt_p$Animal)), length(unique(mut_p$Animal)),
                   sprintf("%d,%.1f", as.integer(round(cond_row$NumDF)), cond_row$DenDF),
                   cond_row$Singular)
      }
      if (nrow(int_row) == 1) {
        add_compat(drug, pathway, paste0("Genotype x Condition (", label_tag, " Pre vs Post)"),
                   int_row$P_Value, int_row$Stat_Str, int_row$Model_Type,
                   mean(wt_p[[pre_col]]), mean(mut_p[[pre_col]]),
                   sd(wt_p[[pre_col]])/sqrt(nrow(wt_p)), sd(mut_p[[pre_col]])/sqrt(nrow(mut_p)),
                   nrow(wt_p), nrow(mut_p),
                   length(unique(wt_p$Animal)), length(unique(mut_p$Animal)),
                   sprintf("%d,%.1f", as.integer(round(int_row$NumDF)), int_row$DenDF),
                   int_row$Singular)
        cat(sprintf("  [G×C]   %s | %s (%s): %s, p = %.4g (%s)\n",
                    drug, pathway, label_tag, int_row$Stat_Str, int_row$P_Value, int_row$Significance))
      }

      # Interaction-gated emmeans post-hoc (Condition within each Genotype)
      if (nrow(p_res$posthoc) > 0) {
        detail_ph[[length(detail_ph) + 1]] <<- p_res$posthoc %>%
          mutate(Drug = drug, Pathway = pathway, Analysis = paste0(label_tag, " Pre vs Post"), .before = 1)

        cond_ph <- p_res$posthoc %>% filter(Direction == "Condition within Genotype")
        for (i in seq_len(nrow(cond_ph))) {
          g <- cond_ph$Stratum[i]
          sub_g <- paired_ok %>% filter(Genotype == g)
          add_compat(
            drug, pathway,
            paste0(g, " Pre vs Post ", drug, " (", label_tag, ", LME emmeans)"),
            cond_ph$p_adjusted[i], cond_ph$Stat_Str[i],
            "LME emmeans post-hoc (BH-FDR, gated on G×C)",
            wt_mean = if (g == "WT") mean(sub_g[[pre_col]]) else NA_real_,
            gnb1_mean = if (g == "GNB1") mean(sub_g[[pre_col]]) else NA_real_,
            wt_n = if (g == "WT") nrow(sub_g) else NA_real_,
            gnb1_n = if (g == "GNB1") nrow(sub_g) else NA_real_,
            wt_anim = if (g == "WT") length(unique(sub_g$Animal)) else NA_real_,
            gnb1_anim = if (g == "GNB1") length(unique(sub_g$Animal)) else NA_real_,
            df_str = sprintf("%.1f", cond_ph$df[i]),
            singular = p_res$singular
          )
          cat(sprintf("    -> Post-hoc %s (%s): %s, p_adj = %.4g (%s)\n",
                      g, cond_ph$Contrast[i], cond_ph$Stat_Str[i], cond_ph$p_adjusted[i], cond_ph$Significance[i]))
        }
      }
    }
  }
}

# 1. GIRK Plateau Deltas & Pre/Post
plat_path <- file.path(data_root, "Plateau_data", "Plateau_Delta_GIRK.csv")
if (file.exists(plat_path)) {
  df_plat <- read.csv(plat_path, stringsAsFactors = FALSE)
  for (drug in c("ML297", "ETX")) {
    for (pw in c("Both", "Perforant", "Schaffer")) {
      sub <- df_plat %>% filter(Drug == drug, Pathway == pw)
      if (nrow(sub) >= 4) {
        run_paired_and_delta(sub, drug, pw, "Pre_Area", "Post_Area", "Delta_Area", "Plateau")
      }
    }
  }
}

# 2. Unitary GABAB Area Deltas & Pre/Post (canonical valid Inclusion='Yes' dataset)
#    Analyze absolute IPSP magnitude |Area| so Delta = |Post| - |Pre| < 0 means attenuation/occlusion
#    (matches Figure 9E bar plot and Supplemental Figure 8B / 10 sign convention).
uni_path <- file.path(data_root, "gabab_analysis", "GIRK_Unitary_GABAB_Deltas.csv")
if (file.exists(uni_path)) {
  df_uni <- read.csv(uni_path, stringsAsFactors = FALSE) %>%
    mutate(
      Pre_Abs_GABAB_Area   = abs(as.numeric(Pre_GABAB_Area)),
      Post_Abs_GABAB_Area  = abs(as.numeric(Post_GABAB_Area)),
      Delta_Abs_GABAB_Area = Post_Abs_GABAB_Area - Pre_Abs_GABAB_Area
    )
  for (drug in c("ML297", "ETX")) {
    for (pw in c("Perforant", "Schaffer")) {
      sub <- df_uni %>% filter(Drug == drug, Pathway == pw)
      if (nrow(sub) >= 4) {
        run_paired_and_delta(sub, drug, pw, "Pre_Abs_GABAB_Area", "Post_Abs_GABAB_Area", "Delta_Abs_GABAB_Area",
                             paste(pw, "Unitary"))
      }
    }
  }
}

# 3. Baclofen Vm Change: Voltage_Change ~ Genotype + (1 | Animal)
bac_path <- file.path(data_root, "gabab_analysis", "Baclofen_Vm_Change.csv")
if (file.exists(bac_path)) {
  df_bac <- read.csv(bac_path, stringsAsFactors = FALSE, check.names = FALSE) %>%
    mutate(Animal = derive_animal(Cell_ID))
  b_res <- fit_lme_animal(df_bac, "Voltage Change")
  if (!is.na(b_res$p_value)) {
    df_s <- sprintf("%d,%.1f", as.integer(round(b_res$num_df)), b_res$den_df)
    add_compat("Baclofen", "Both", "WT vs GNB1 (ΔVm)",
               b_res$p_value, b_res$stat_str, b_res$test,
               b_res$mean_wt, b_res$mean_mut, b_res$sem_wt, b_res$sem_mut,
               b_res$n_wt, b_res$n_mut, b_res$anim_wt, b_res$anim_mut,
               df_s, b_res$singular)
    detail_anova[[length(detail_anova) + 1]] <- tibble(
      Drug = "Baclofen", Pathway = "Both", Analysis = "Baclofen Delta Vm",
      Effect = "Genotype", NumDF = b_res$num_df, DenDF = b_res$den_df,
      F_value = b_res$f_value, P_Value = b_res$p_value,
      Significance = b_res$significance, Stat_Str = b_res$stat_str,
      Model_Type = b_res$test, Singular = b_res$singular
    )
    cat(sprintf("  [Baclofen ΔVm] %s, p = %.4g (%s) [WT n=%d/%d, GNB1 n=%d/%d]\n",
                b_res$stat_str, b_res$p_value, b_res$significance,
                b_res$n_wt, b_res$anim_wt, b_res$n_mut, b_res$anim_mut))
  }
}

out_compat <- bind_rows(compat_rows)
out_path <- file.path(data_root, "Plateau_data", "LME_Stats_Figure_8.csv")
write.csv(out_compat, out_path, row.names = FALSE)
cat("\n✓ Saved Figure 8 LME stats to:", out_path, "(", nrow(out_compat), "rows)\n")

if (length(detail_anova) > 0) {
  write.csv(bind_rows(detail_anova), file.path(data_root, "Plateau_data", "LME_Detailed_Figure_8_ANOVA.csv"), row.names = FALSE)
}
if (length(detail_ph) > 0) {
  write.csv(bind_rows(detail_ph), file.path(data_root, "Plateau_data", "LME_Detailed_Figure_8_PostHoc.csv"), row.names = FALSE)
}
cat("\nDone.\n")
