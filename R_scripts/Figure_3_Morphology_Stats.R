#!/usr/bin/env Rscript
################################################################################
# Figure_3_Morphology_Stats.R
# Figure 3 (Original Morph Fig): CA1 Pyramidal Cell Morphology Statistics
#
# STATISTICAL MODELS:
#   - Sholl Intersections (repeated measurements across Radius per cell):
#       Inters ~ Genotype * Radius_Factor + (1 | Animal) + (1 | Subject)
#     with Type III ANOVA + interaction-gated emmeans post-hoc (BH-FDR across radii).
#   - Dendrite Summary Properties (single value per cell: Total Branch Length,
#     Number of Terminal Branches, Basal & Apical):
#       metric ~ Genotype + (1 | Animal)
#
# OUTPUTS:
#   - paper_data/Morphology_Analysis/Stats_Results_Figure_3.csv
#   - paper_data/Morphology_Analysis/Sholl_LME_ANOVA.csv
#   - paper_data/Morphology_Analysis/Sholl_LME_PostHoc_FDR.csv
################################################################################

source(if (file.exists("R_scripts/lme_helpers.R")) "R_scripts/lme_helpers.R" else "lme_helpers.R")

cat("\n==============================================================================\n")
cat("FIGURE 3: MORPHOLOGY LME STATISTICS\n")
cat("==============================================================================\n\n")

morph_dir <- get_data_root("Morphology_Analysis")
rows <- list()
sholl_anova_list <- list()
sholl_ph_list <- list()

# 1. Sholl Intersections: Inters ~ Genotype * Radius + (1 | Animal) + (1 | Subject)
sholl_path <- file.path(morph_dir, "Sholl_Intersections_Raw.csv")
if (file.exists(sholl_path)) {
  cat("--- Panels D & E: Sholl Analysis (LME: (1 | Animal) + (1 | Subject)) ---\n")
  df_sh <- read.csv(sholl_path, stringsAsFactors = FALSE, check.names = FALSE) %>%
    mutate(
      Subject = as.character(Cell_ID),
      Animal = derive_animal(Cell_ID),
      Genotype = factor(std_genotype(Genotype), levels = c("WT", "GNB1")),
      Inters = as.numeric(`Inters.`)
    )

  for (spec in list(
    list(panel = "Fig 3B", cdf_panel = "Fig 3D", dtype = "Basal",  cond = df_sh$Radius < 0, comp = "Basal Sholl Intersections (LME): WT vs GNB1"),
    list(panel = "Fig 3C", cdf_panel = "Fig 3E", dtype = "Apical", cond = df_sh$Radius > 0, comp = "Apical Sholl Intersections (LME): WT vs GNB1")
  )) {
    sub <- df_sh[spec$cond, ] %>%
      mutate(AbsRadius = abs(Radius), Radius_Factor = factor(AbsRadius)) %>%
      filter(!is.na(Inters))
    sub_all <- sub
    # Keep radii represented in both genotypes so interaction is estimable
    valid_r <- sub %>% group_by(Radius_Factor) %>%
      summarise(n_g = n_distinct(Genotype), .groups = "drop") %>%
      filter(n_g == 2) %>% pull(Radius_Factor)
    sub <- sub %>% filter(Radius_Factor %in% valid_r) %>% mutate(Radius_Factor = droplevels(Radius_Factor))

    res <- fit_lme_2way(sub, "Inters", "Genotype", "Radius_Factor",
                        animal_col = "Animal", subject_col = "Subject",
                        repeated = TRUE, posthoc_adjust = "BH")
    if (nrow(res$anova) > 0) {
      sholl_anova_list[[length(sholl_anova_list) + 1]] <- res$anova %>%
        mutate(Figure_Panel = spec$panel, Dendrite_Type = spec$dtype, .before = 1)

      g_row <- res$anova %>% filter(Effect == "Genotype")
      i_row <- res$anova %>% filter(Effect == "Genotype:Radius_Factor")
      cat(sprintf("  [%s] %s Sholl | Genotype: %s p=%.4g (%s) | G×Radius: %s p=%.4g (%s)\n",
                  spec$panel, spec$dtype,
                  g_row$Stat_Str[1], g_row$P_Value[1], g_row$Significance[1],
                  i_row$Stat_Str[1], i_row$P_Value[1], i_row$Significance[1]))

      wt_cells <- sub %>% filter(Genotype == "WT")
      mut_cells <- sub %>% filter(Genotype == "GNB1")
      n_wt_c <- n_distinct(wt_cells$Subject); a_wt_c <- n_distinct(wt_cells$Animal)
      n_mut_c <- n_distinct(mut_cells$Subject); a_mut_c <- n_distinct(mut_cells$Animal)
      m_wt_c <- mean(wt_cells$Inters, na.rm = TRUE); s_wt_c <- sd(wt_cells$Inters, na.rm = TRUE) / sqrt(nrow(wt_cells))
      m_mut_c <- mean(mut_cells$Inters, na.rm = TRUE); s_mut_c <- sd(mut_cells$Inters, na.rm = TRUE) / sqrt(nrow(mut_cells))

      rows[[length(rows) + 1]] <- tibble(
        Figure_Panel = spec$panel,
        Comparison = spec$comp,
        Test_Used = "LME (1 | Animal) + (1 | Subject) [Genotype main effect]",
        Statistic = g_row$Stat_Str[1],
        Degrees_of_Freedom = sprintf("%d,%.1f", as.integer(round(g_row$NumDF[1])), g_row$DenDF[1]),
        P_Value = g_row$P_Value[1],
        Significance = g_row$Significance[1],
        Mean_WT = m_wt_c, SEM_WT = s_wt_c, N_WT = n_wt_c, N_Animals_WT = a_wt_c,
        Mean_GNB1 = m_mut_c, SEM_GNB1 = s_mut_c, N_GNB1 = n_mut_c, N_Animals_GNB1 = a_mut_c,
        Singular = g_row$Singular[1],
        Notes = sprintf("Genotype:Radius %s, p=%.4g (%s)", i_row$Stat_Str[1], i_row$P_Value[1], i_row$Significance[1])
      )
      rows[[length(rows) + 1]] <- tibble(
        Figure_Panel = paste0(spec$panel, " (Interaction)"),
        Comparison = paste0(spec$dtype, " Sholl (Genotype x Radius)"),
        Test_Used = "LME (1 | Animal) + (1 | Subject) [Interaction]",
        Statistic = i_row$Stat_Str[1],
        Degrees_of_Freedom = sprintf("%d,%.1f", as.integer(round(i_row$NumDF[1])), i_row$DenDF[1]),
        P_Value = i_row$P_Value[1],
        Significance = i_row$Significance[1],
        Mean_WT = m_wt_c, SEM_WT = s_wt_c, N_WT = n_wt_c, N_Animals_WT = a_wt_c,
        Mean_GNB1 = m_mut_c, SEM_GNB1 = s_mut_c, N_GNB1 = n_mut_c, N_Animals_GNB1 = a_mut_c,
        Singular = i_row$Singular[1],
        Notes = sprintf("Inters ~ Genotype * Radius + (1 | Animal) + (1 | Subject)")
      )
      if (nrow(res$posthoc) > 0) {
        sholl_ph_list[[length(sholl_ph_list) + 1]] <- res$posthoc %>%
          filter(Direction == "Genotype within Radius_Factor") %>%
          mutate(Figure_Panel = spec$panel, Dendrite_Type = spec$dtype, .before = 1)
      }
    }

    # Panels D & E: Exact animal-clustered permutation two-sample KS test on per-cell normalized Sholl CDFs
    radii_all <- sort(unique(sub_all$AbsRadius))
    cell_meta <- sub_all %>% distinct(Subject, Animal, Genotype) %>% arrange(Subject)
    cell_mat <- matrix(0, nrow = nrow(cell_meta), ncol = length(radii_all))
    cell_mean_r <- numeric(nrow(cell_meta))
    for (ci in seq_len(nrow(cell_meta))) {
      g_df <- sub_all %>% filter(Subject == cell_meta$Subject[ci]) %>%
        group_by(AbsRadius) %>% summarise(val = sum(Inters, na.rm = TRUE), .groups = "drop")
      v <- rep(0, length(radii_all))
      idx_m <- match(g_df$AbsRadius, radii_all)
      v[idx_m] <- g_df$val
      tot_v <- sum(v)
      cell_mat[ci, ] <- cumsum(v) / tot_v
      cell_mean_r[ci] <- sum(radii_all * v) / tot_v
    }
    anim_meta <- cell_meta %>% distinct(Animal, Genotype) %>% arrange(Animal)
    n_anim <- nrow(anim_meta)
    n_gn_anim <- sum(anim_meta$Genotype == "GNB1")
    anim_cdf_sum <- matrix(0, nrow = n_anim, ncol = length(radii_all))
    anim_ncells <- numeric(n_anim)
    for (ai in seq_len(n_anim)) {
      m_a <- cell_meta$Animal == anim_meta$Animal[ai]
      anim_cdf_sum[ai, ] <- colSums(cell_mat[m_a, , drop = FALSE])
      anim_ncells[ai] <- sum(m_a)
    }
    obs_gn <- anim_meta$Genotype == "GNB1"
    cdf_gn <- colSums(anim_cdf_sum[obs_gn, , drop = FALSE]) / sum(anim_ncells[obs_gn])
    cdf_wt <- colSums(anim_cdf_sum[!obs_gn, , drop = FALSE]) / sum(anim_ncells[!obs_gn])
    obs_D <- max(abs(cdf_gn - cdf_wt))
    r_max_D <- radii_all[which.max(abs(cdf_gn - cdf_wt))]

    combs <- combn(n_anim, n_gn_anim)
    n_perms <- ncol(combs)
    tot_cdf_all <- colSums(anim_cdf_sum)
    tot_nc_all <- sum(anim_ncells)
    ge_cnt <- 0L
    for (pi in seq_len(n_perms)) {
      idx <- combs[, pi]
      nc1 <- sum(anim_ncells[idx])
      nc0 <- tot_nc_all - nc1
      c1 <- colSums(anim_cdf_sum[idx, , drop = FALSE]) / nc1
      c0 <- (tot_cdf_all - colSums(anim_cdf_sum[idx, , drop = FALSE])) / nc0
      if (max(abs(c1 - c0)) >= obs_D - 1e-12) ge_cnt <- ge_cnt + 1L
    }
    p_ks_perm <- ge_cnt / n_perms
    sig_ks <- sig_stars(p_ks_perm)
    wt_mr <- cell_mean_r[cell_meta$Genotype == "WT"]
    gn_mr <- cell_mean_r[cell_meta$Genotype == "GNB1"]
    cat(sprintf("  [%s] %s Sholl CDF (Exact Animal-Clustered Perm KS, %d perms): D=%.5f (at r=%g um), p=%.4f (%s)\n",
                spec$cdf_panel, spec$dtype, n_perms, obs_D, r_max_D, p_ks_perm, sig_ks))
    rows[[length(rows) + 1]] <- tibble(
      Figure_Panel = spec$cdf_panel,
      Comparison = paste0(spec$dtype, " Sholl CDF (Animal-Clustered Permutation KS): WT vs GNB1"),
      Test_Used = sprintf("Exact animal-clustered permutation KS test (%d mouse permutations)", n_perms),
      Statistic = sprintf("D=%.4f", obs_D),
      Degrees_of_Freedom = NA_character_,
      P_Value = p_ks_perm,
      Significance = sig_ks,
      Mean_WT = mean(wt_mr), SEM_WT = sd(wt_mr) / sqrt(length(wt_mr)),
      N_WT = length(wt_mr), N_Animals_WT = sum(!obs_gn),
      Mean_GNB1 = mean(gn_mr), SEM_GNB1 = sd(gn_mr) / sqrt(length(gn_mr)),
      N_GNB1 = length(gn_mr), N_Animals_GNB1 = n_gn_anim,
      Singular = NA,
      Notes = sprintf("Per-cell equal-weighted Sholl CDF; max |diff| at r=%g um; Mean/SEM = per-cell weighted mean intersection radius (um); %d/%d exact mouse permutations >= D_obs", r_max_D, ge_cnt, n_perms)
    )
  }
}

# 2. Dendrite Properties: metric ~ Genotype + (1 | Animal)
prop_path <- file.path(morph_dir, "Dendrite_Properties_All.csv")
if (file.exists(prop_path)) {
  cat("\n--- Panels F & G: Dendrite Properties (LME: (1 | Animal)) ---\n")
  df_p <- read.csv(prop_path, stringsAsFactors = FALSE)
  if (!"Animal" %in% names(df_p) && "Cell_ID" %in% names(df_p)) {
    df_p$Animal <- derive_animal(df_p$Cell_ID)
  }

  prop_specs <- list(
    list(panel = "Fig 3F (Left)",  dtype = "Basal",  col = "branch_sum",          comp = "Basal Total Branch Length"),
    list(panel = "Fig 3F (Right)", dtype = "Apical", col = "branch_sum",          comp = "Apical Total Branch Length"),
    list(panel = "Fig 3G (Left)",  dtype = "Basal",  col = "N_terminal_branches", comp = "Basal Terminal Branches"),
    list(panel = "Fig 3G (Right)", dtype = "Apical", col = "N_terminal_branches", comp = "Apical Terminal Branches")
  )
  for (sp in prop_specs) {
    sub <- df_p %>% filter(Dendrite_Type == sp$dtype)
    r <- if ("Animal" %in% names(sub)) fit_lme_animal(sub, sp$col) else fit_lm_1way(sub, sp$col)
    df_s <- if (!is.na(r$num_df)) sprintf("%d,%.1f", as.integer(round(r$num_df)), r$den_df) else NA_character_
    cat(sprintf("  [%s] %-28s: %s, p = %.4g (%s) [WT n=%d/%d, GNB1 n=%d/%d]%s\n",
                sp$panel, sp$comp, r$stat_str, r$p_value, r$significance,
                r$n_wt, r$anim_wt, r$n_mut, r$anim_mut,
                if (isTRUE(r$singular)) " [singular]" else ""))
    rows[[length(rows) + 1]] <- tibble(
      Figure_Panel = sp$panel,
      Comparison = sp$comp,
      Test_Used = r$test,
      Statistic = r$stat_str,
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
out_csv <- file.path(morph_dir, "LME_Stats_Figure_3.csv")
write.csv(out_df, out_csv, row.names = FALSE)
cat("\n✓ Saved Figure 3 LME stats to:", out_csv, "(", nrow(out_df), "rows)\n")
if (length(sholl_anova_list) > 0) write.csv(bind_rows(sholl_anova_list), file.path(morph_dir, "Sholl_LME_ANOVA.csv"), row.names = FALSE)
if (length(sholl_ph_list) > 0) write.csv(bind_rows(sholl_ph_list), file.path(morph_dir, "Sholl_LME_PostHoc_FDR.csv"), row.names = FALSE)
cat("Done.\n")

