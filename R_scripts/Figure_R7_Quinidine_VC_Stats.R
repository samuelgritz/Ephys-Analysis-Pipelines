#!/usr/bin/env Rscript
################################################################################
# Figure R7 & R8: Quinidine VC Ramp & Input Resistance Stats (E/I LME + FDR)
#
# Exact model formula and FDR pipeline from R_scripts/Figure_5_6_All_Stats.R:
#   Linear Mixed Effects (LME) via lme4::lmer + lmerTest::anova + emmeans:
#     response ~ Genotype + Genotype * Voltage_Factor + (1 | Animal) + (1 | Subject)
#   Within-genotype drug effect (TTX vs TTX + Quinidine):
#     Current_nA ~ Condition + Condition * Voltage_Factor + (1 | Animal) + (1 | Subject)
#   Input resistance (TTX vs TTX + Quinidine):
#     Rin_MOhm ~ Genotype + Genotype * Condition + (1 | Animal) + (1 | Subject)
#
#   Animal  = date portion of Cell_ID (each date = one mouse)
#   Subject = Cell_ID (each cell nested within an animal)
#
# FDR CORRECTION LOGIC (identical to Figure_5_6_All_Stats.R):
#   For each Analysis x Pathway/Range group:
#     1. Check if the INTERACTION EFFECT (e.g. Genotype:Voltage_Factor) is
#        significant (p < 0.05)
#     2. If YES: Pool the post-hoc emmeans p-values across levels and apply
#        Benjamini-Hochberg FDR correction (method = "fdr") WITHIN that group only
#     3. If NO: No post-hoc tests are run (no p-values to correct)
#
# Usage:
#   /Users/samgritz/opt/anaconda3/envs/rdev/bin/Rscript R_scripts/Figure_R7_Quinidine_VC_Stats.R [tag]
################################################################################

suppressPackageStartupMessages({
  library(tidyverse)
  library(lme4)
  library(lmerTest)
  library(emmeans)
})

sig_func <- function(p) {
  ifelse(is.na(p), "ns",
    ifelse(p < 0.001, "***",
      ifelse(p < 0.01, "**",
        ifelse(p < 0.05, "*", "ns"))))
}

################################################################################
# 1. LOAD AND PREPARE DATA
################################################################################

if (dir.exists("paper_data")) {
  data_dir <- "paper_data/Paper_Revision_data/Quinidine_VC"
} else if (dir.exists("../paper_data")) {
  data_dir <- "../paper_data/Paper_Revision_data/Quinidine_VC"
} else {
  stop("ERROR: 'paper_data' directory not found. Run from project root or R_scripts/.")
}

args <- commandArgs(trailingOnly = TRUE)
tag <- if (length(args) >= 1) args[1] else ""

iv_file <- file.path(data_dir, paste0("Quinidine_VC_IV_Long", tag, ".csv"))
cell_file <- file.path(data_dir, paste0("Quinidine_VC_Cell_Summary", tag, ".csv"))
rin_file <- file.path(data_dir, "Quinidine_CC_Rin_Summary.csv")

if (!file.exists(iv_file) || !file.exists(cell_file)) {
  stop("ERROR: Input CSVs not found in ", data_dir,
       "\nRun the Figure R7 setup/analysis cells in Revision_Figures_Notebook.ipynb first.")
}

iv_df <- read.csv(iv_file, stringsAsFactors = FALSE) %>%
  mutate(
    Subject = as.factor(Cell_ID),
    # Derive Animal from Cell_ID: strip _cN suffix (each date = one mouse)
    Animal = as.factor(sub("_c[0-9]+$", "", as.character(Cell_ID))),
    Genotype = factor(Genotype, levels = c("WT", "I80T/+")),
    Voltage_Factor = factor(paste0("V", Voltage_mV),
                            levels = paste0("V", sort(unique(Voltage_mV))))
  )

cell_df <- read.csv(cell_file, stringsAsFactors = FALSE) %>%
  mutate(
    Subject = as.factor(Cell_ID),
    Animal = as.factor(sub("_c[0-9]+$", "", as.character(Cell_ID))),
    Genotype = factor(Genotype, levels = c("WT", "I80T/+"))
  )

# Attach -60 mV endpoints directly from IV long table (physiological near-resting voltage)
m60_df <- iv_df %>%
  filter(Voltage_mV == -60) %>%
  transmute(
    Cell_ID = as.character(Cell_ID),
    Pct_Block_m60 = Pct_Block,
    Quin_Sens_I_m60_pA = 1000 * Quin_Sensitive_I_nA
  )
cell_df <- cell_df %>%
  select(-any_of(c("Pct_Block_m60", "Quin_Sens_I_m60_pA"))) %>%
  left_join(m60_df, by = "Cell_ID")

cat("\n==============================================================================\n")
cat("FIGURE R7 & R8: QUINIDINE STATS WITH FDR CORRECTION (E/I LME STRUCTURE)\n")
cat("==============================================================================\n")
cat(sprintf("File tag: '%s'\n", tag))
cat(sprintf("Subjects (cells): %d (%d WT, %d I80T/+)\n",
            nrow(cell_df), sum(cell_df$Genotype == "WT"), sum(cell_df$Genotype == "I80T/+")))
cat(sprintf("Animals (dates):  %d\n\n", length(unique(cell_df$Animal))))

all_anova_results <- list()
all_uncorrected_pvalues <- list()

################################################################################
# 2. HELPER FUNCTION: run_lmer_analysis (matches Figure_5_6_All_Stats.R)
################################################################################

run_lmer_analysis <- function(data, formula_str, analysis_name, pathway_name,
                              comparison_name, fdr_group, effect_to_test = "interaction",
                              analysis_label = analysis_name) {

  model_cols <- c("Subject", "Animal", "Genotype", "Condition", "Voltage_Factor", "Voltage_mV", analysis_name)
  model_data <- data %>%
    select(all_of(model_cols[model_cols %in% names(data)])) %>%
    drop_na(all_of(analysis_name))

  if ("Voltage_Factor" %in% names(model_data)) {
    model_data$Voltage_Factor <- droplevels(model_data$Voltage_Factor)
  }

  # Fit LME model: Y ~ Genotype + Genotype * Voltage_Factor + (1 | Animal) + (1 | Subject)
  model <- tryCatch({
    suppressMessages(lmer(as.formula(formula_str), data = model_data, REML = TRUE))
  }, error = function(e) {
    cat("    Error fitting model:", conditionMessage(e), "\n")
    return(NULL)
  })

  if (is.null(model)) return(list(anova = NULL, posthoc = NULL))

  # Extract ANOVA table (Type III via lmerTest::anova)
  anova_result <- anova(model)
  anova_df <- as.data.frame(anova_result)
  anova_df$Effect <- rownames(anova_df)
  colnames(anova_df)[colnames(anova_df) == "Pr(>F)"] <- "P_Value"
  anova_df$Analysis <- analysis_label
  anova_df$Pathway <- pathway_name
  anova_df$Comparison <- comparison_name

  # Calculate group-level summary statistics (Mean +/- SEM)
  group_col <- if (grepl("Genotype", formula_str)) "Genotype" else "Condition"
  summary_stats <- model_data %>%
    group_by(!!sym(group_col)) %>%
    summarise(
      Mean = mean(!!sym(analysis_name), na.rm = TRUE),
      SEM = sd(!!sym(analysis_name), na.rm = TRUE) / sqrt(n()),
      .groups = "drop"
    ) %>%
    pivot_wider(
      names_from = !!sym(group_col),
      values_from = c(Mean, SEM)
    )

  anova_df <- cbind(anova_df, summary_stats)
  anova_df$Significant <- sig_func(anova_df$P_Value)
  rownames(anova_df) <- NULL

  # Determine INTERACTION and MAIN EFFECT p-values
  if (effect_to_test == "interaction") {
    interaction_rows <- grep(":", anova_df$Effect)
    if (length(interaction_rows) > 0) {
      p_val <- anova_df$P_Value[interaction_rows[1]]
      main_p <- anova_df$P_Value[1]
    } else {
      p_val <- NA
      main_p <- anova_df$P_Value[1]
    }
  } else {
    p_val <- anova_df$P_Value[1]
    main_p <- p_val
  }

  # Post-hoc pairwise comparisons (emmeans)
  # ONLY RUN IF INTERACTION IS SIGNIFICANT (p < 0.05), matching Figure_5_6_All_Stats.R
  posthoc_list <- list()
  if (!is.na(p_val) && p_val < 0.05) {
    if (grepl("Genotype", formula_str) && grepl("Voltage_Factor", formula_str)) {
      emm <- emmeans(model, pairwise ~ Genotype | Voltage_Factor)
      by_col <- "Voltage_Factor"
    } else if (grepl("Condition", formula_str) && grepl("Voltage_Factor", formula_str)) {
      emm <- emmeans(model, pairwise ~ Condition | Voltage_Factor)
      by_col <- "Voltage_Factor"
    } else if (grepl("Genotype", formula_str) && grepl("Condition", formula_str)) {
      emm <- emmeans(model, pairwise ~ Genotype | Condition)
      by_col <- "Condition"
      # Also extract within-genotype Condition contrasts (Pre vs Post drug within WT and within I80T/+)
      emm_cond <- emmeans(model, pairwise ~ Condition | Genotype)
      c_cond <- as.data.frame(summary(emm_cond$contrasts, adjust = "none"))
      for (j in seq_len(nrow(c_cond))) {
        posthoc_list[[length(posthoc_list) + 1]] <- list(
          Analysis = analysis_label,
          Pathway = pathway_name,
          Comparison = paste0(comparison_name, "_WithinGeno"),
          Level = as.character(c_cond$Genotype[j]),
          estimate = c_cond$estimate[j],
          SE = c_cond$SE[j],
          df = c_cond$df[j],
          t_ratio = c_cond$t.ratio[j],
          p_value_uncorrected = c_cond$p.value[j],
          FDR_Group = paste0(fdr_group, " [WithinGeno]"),
          Main_Effect_p = main_p,
          Interaction_p = p_val
        )
      }
    } else {
      emm <- NULL
      by_col <- NULL
    }

    if (!is.null(emm)) {
      contrasts <- as.data.frame(summary(emm$contrasts, adjust = "none"))
      for (i in seq_len(nrow(contrasts))) {
        posthoc_list[[length(posthoc_list) + 1]] <- list(
          Analysis = analysis_label,
          Pathway = pathway_name,
          Comparison = comparison_name,
          Level = as.character(contrasts[[by_col]][i]),
          estimate = contrasts$estimate[i],
          SE = contrasts$SE[i],
          df = contrasts$df[i],
          t_ratio = contrasts$t.ratio[i],
          p_value_uncorrected = contrasts$p.value[i],
          FDR_Group = fdr_group,
          Main_Effect_p = main_p,
          Interaction_p = p_val
        )
      }
    }
  }

  return(list(anova = anova_df, posthoc = posthoc_list, main_p = main_p, interaction_p = p_val))
}

################################################################################
# 3. RUN I-V, PRE/POST-DRUG, AND INPUT RESISTANCE LME ANALYSES
################################################################################

# 3a. Quinidine-sensitive raw current: Inward range (-100 to 0 mV, Paper Figure Panel A)
res_inward <- run_lmer_analysis(
  data = iv_df %>% filter(Voltage_mV <= 0),
  formula_str = "Quin_Sensitive_I_nA ~ Genotype + Genotype * Voltage_Factor + (1 | Animal) + (1 | Subject)",
  analysis_name = "Quin_Sensitive_I_nA",
  pathway_name = "Inward_m100_to_0mV",
  comparison_name = "WT_vs_I80T",
  fdr_group = "Quin_Sensitive_I_nA x Inward_m100_to_0mV",
  analysis_label = "Quin_Sensitive_I_nA (-100 to 0 mV)"
)
all_anova_results[[length(all_anova_results) + 1]] <- res_inward$anova
all_uncorrected_pvalues <- c(all_uncorrected_pvalues, res_inward$posthoc)

# 3b. Quinidine-sensitive raw current: Full range (-100 to +100 mV, Inset / Figure R7B)
res_full <- run_lmer_analysis(
  data = iv_df,
  formula_str = "Quin_Sensitive_I_nA ~ Genotype + Genotype * Voltage_Factor + (1 | Animal) + (1 | Subject)",
  analysis_name = "Quin_Sensitive_I_nA",
  pathway_name = "Full_m100_to_p100mV",
  comparison_name = "WT_vs_I80T",
  fdr_group = "Quin_Sensitive_I_nA x Full_m100_to_p100mV",
  analysis_label = "Quin_Sensitive_I_nA (-100 to +100 mV)"
)
all_anova_results[[length(all_anova_results) + 1]] <- res_full$anova
all_uncorrected_pvalues <- c(all_uncorrected_pvalues, res_full$posthoc)

# 3c. Normalized Quinidine-sensitive current (% of TTX at +100 mV)
res_norm <- run_lmer_analysis(
  data = iv_df,
  formula_str = "Norm_Quin_Sensitive_Pct_of_TTX100 ~ Genotype + Genotype * Voltage_Factor + (1 | Animal) + (1 | Subject)",
  analysis_name = "Norm_Quin_Sensitive_Pct_of_TTX100",
  pathway_name = "Full_m100_to_p100mV",
  comparison_name = "WT_vs_I80T",
  fdr_group = "Norm_Quin_Sensitive x Full_m100_to_p100mV",
  analysis_label = "Norm_Quin_Sensitive (% of TTX at +100 mV)"
)
all_anova_results[[length(all_anova_results) + 1]] <- res_norm$anova
all_uncorrected_pvalues <- c(all_uncorrected_pvalues, res_norm$posthoc)

# 3d. Pointwise % Block = 100 * (TTX - Quin) / TTX(V) outside reversal potential (-100 & -40 to +100 mV)
res_pct <- run_lmer_analysis(
  data = iv_df %>% filter(Voltage_mV == -100 | Voltage_mV >= -40),
  formula_str = "Pct_Block ~ Genotype + Genotype * Voltage_Factor + (1 | Animal) + (1 | Subject)",
  analysis_name = "Pct_Block",
  pathway_name = "NonReversal_Voltages",
  comparison_name = "WT_vs_I80T",
  fdr_group = "Pct_Block x NonReversal_Voltages",
  analysis_label = "Pct_Block (TTX - Quin) / TTX(V)"
)
all_anova_results[[length(all_anova_results) + 1]] <- res_pct$anova
all_uncorrected_pvalues <- c(all_uncorrected_pvalues, res_pct$posthoc)

# 3e. Within-genotype drug effect (TTX vs TTX + Quinidine across voltages, matching 4c/4d in Figure_5_6_All_Stats.R)
iv_cond_long <- bind_rows(
  iv_df %>% transmute(Subject, Animal, Genotype, Voltage_mV, Voltage_Factor,
                      Condition = factor("TTX", levels = c("TTX", "TTX + Quinidine")),
                      Current_nA = TTX_I_nA),
  iv_df %>% transmute(Subject, Animal, Genotype, Voltage_mV, Voltage_Factor,
                      Condition = factor("TTX + Quinidine", levels = c("TTX", "TTX + Quinidine")),
                      Current_nA = Quin_I_nA)
)

for (g_lbl in c("WT", "I80T/+")) {
  res_drug <- run_lmer_analysis(
    data = iv_cond_long %>% filter(Genotype == g_lbl),
    formula_str = "Current_nA ~ Condition + Condition * Voltage_Factor + (1 | Animal) + (1 | Subject)",
    analysis_name = "Current_nA",
    pathway_name = "Full_m100_to_p100mV",
    comparison_name = paste0(g_lbl, "_TTX_vs_Quinidine"),
    fdr_group = paste0(g_lbl, "_TTX_vs_Quinidine x Full_m100_to_p100mV"),
    analysis_label = paste0("Within_", g_lbl, "_TTX_vs_Quinidine (-100 to +100 mV)")
  )
  all_anova_results[[length(all_anova_results) + 1]] <- res_drug$anova
  all_uncorrected_pvalues <- c(all_uncorrected_pvalues, res_drug$posthoc)
}

# 3f. Pre- vs Post-drug at -100 mV, -50 mV, and +100 mV: Current_nA ~ Genotype + Genotype * Condition + (1 | Animal) + (1 | Subject)
for (pv in c(-100, -50, 100)) {
  tag_v <- ifelse(pv == -100, "m100", ifelse(pv == -50, "m50", "p100"))
  t_col <- paste0("TTX_I_", tag_v, "_nA")
  q_col <- paste0("Quin_I_", tag_v, "_nA")
  if (!(t_col %in% names(cell_df)) || !(q_col %in% names(cell_df))) next
  long_cond <- bind_rows(
    cell_df %>% transmute(Subject, Animal, Genotype,
                          Condition = factor("TTX", levels = c("TTX", "TTX + Quinidine")),
                          Current_nA = .data[[t_col]]),
    cell_df %>% transmute(Subject, Animal, Genotype,
                          Condition = factor("TTX + Quinidine", levels = c("TTX", "TTX + Quinidine")),
                          Current_nA = .data[[q_col]])
  )
  res_pv <- run_lmer_analysis(
    data = long_cond,
    formula_str = "Current_nA ~ Genotype + Genotype * Condition + (1 | Animal) + (1 | Subject)",
    analysis_name = "Current_nA",
    pathway_name = sprintf("%+d_mV", pv),
    comparison_name = "WT_vs_I80T_x_Drug",
    fdr_group = sprintf("PrePost_Drug x %+d_mV", pv),
    analysis_label = sprintf("Pre vs Post Drug at %+d mV: Current (nA)", pv)
  )
  all_anova_results[[length(all_anova_results) + 1]] <- res_pv$anova
  all_uncorrected_pvalues <- c(all_uncorrected_pvalues, res_pv$posthoc)
}

# 3f2. Two-voltage % block (-100 mV & -60 mV, Paper Figure 3 Panel B):
#      Pct_Block ~ Genotype + Genotype * Voltage_Factor + (1 | Animal) + (1 | Subject)
if (all(c("Pct_Block_m100", "Pct_Block_m60") %in% names(cell_df))) {
  pct_two_v60 <- bind_rows(
    cell_df %>% transmute(Subject, Animal, Genotype,
                          Voltage_Factor = factor("V-100", levels = c("V-100", "V-60")),
                          Pct_Block = Pct_Block_m100),
    cell_df %>% transmute(Subject, Animal, Genotype,
                          Voltage_Factor = factor("V-60", levels = c("V-100", "V-60")),
                          Pct_Block = Pct_Block_m60)
  )
  res_pct_2v60 <- run_lmer_analysis(
    data = pct_two_v60,
    formula_str = "Pct_Block ~ Genotype + Genotype * Voltage_Factor + (1 | Animal) + (1 | Subject)",
    analysis_name = "Pct_Block",
    pathway_name = "m100_and_m60_mV",
    comparison_name = "WT_vs_I80T",
    fdr_group = "Pct_Block_TwoVoltage x m100_and_m60_mV",
    analysis_label = "Pct_Block (-100 mV & -60 mV, Panel B)"
  )
  all_anova_results[[length(all_anova_results) + 1]] <- res_pct_2v60$anova
  all_uncorrected_pvalues <- c(all_uncorrected_pvalues, res_pct_2v60$posthoc)
}

# Companion two-voltage % block (-100 mV & -50 mV)
if (all(c("Pct_Block_m100", "Pct_Block_m50") %in% names(cell_df))) {
  pct_two_v <- bind_rows(
    cell_df %>% transmute(Subject, Animal, Genotype,
                          Voltage_Factor = factor("V-100", levels = c("V-100", "V-50")),
                          Pct_Block = Pct_Block_m100),
    cell_df %>% transmute(Subject, Animal, Genotype,
                          Voltage_Factor = factor("V-50", levels = c("V-100", "V-50")),
                          Pct_Block = Pct_Block_m50)
  )
  res_pct_2v <- run_lmer_analysis(
    data = pct_two_v,
    formula_str = "Pct_Block ~ Genotype + Genotype * Voltage_Factor + (1 | Animal) + (1 | Subject)",
    analysis_name = "Pct_Block",
    pathway_name = "m100_and_m50_mV",
    comparison_name = "WT_vs_I80T",
    fdr_group = "Pct_Block_TwoVoltage x m100_and_m50_mV",
    analysis_label = "Pct_Block (-100 mV & -50 mV, companion)"
  )
  all_anova_results[[length(all_anova_results) + 1]] <- res_pct_2v$anova
  all_uncorrected_pvalues <- c(all_uncorrected_pvalues, res_pct_2v$posthoc)
}

# 3g. Input Resistance (CC -50 pA step, TTX vs TTX + Quinidine): Rin_MOhm ~ Genotype + Genotype * Condition + (1 | Animal) + (1 | Subject)
if (file.exists(rin_file)) {
  rin_df <- read.csv(rin_file, stringsAsFactors = FALSE) %>%
    mutate(
      Subject = as.factor(Cell),
      Animal = as.factor(sub("_c[0-9]+$", "", as.character(Cell))),
      Genotype = factor(Genotype, levels = c("WT", "I80T/+")),
      Pct_Delta_Rin = 100.0 * Delta.Rin..MOhm. / Rin.TTX..MOhm.
    )
  rin_long <- bind_rows(
    rin_df %>% transmute(Subject, Animal, Genotype,
                         Condition = factor("TTX", levels = c("TTX", "TTX + Quinidine")),
                         Rin_MOhm = Rin.TTX..MOhm.),
    rin_df %>% transmute(Subject, Animal, Genotype,
                         Condition = factor("TTX + Quinidine", levels = c("TTX", "TTX + Quinidine")),
                         Rin_MOhm = Rin.TTX...Quinidine..MOhm.)
  ) %>% filter(!is.na(Rin_MOhm))

  res_rin <- run_lmer_analysis(
    data = rin_long,
    formula_str = "Rin_MOhm ~ Genotype + Genotype * Condition + (1 | Animal) + (1 | Subject)",
    analysis_name = "Rin_MOhm",
    pathway_name = "CC_m50pA_Step",
    comparison_name = "WT_vs_I80T_x_Drug",
    fdr_group = "Input_Resistance x CC_m50pA_Step",
    analysis_label = "Input Resistance (-50 pA step): TTX vs TTX + Quinidine"
  )
  all_anova_results[[length(all_anova_results) + 1]] <- res_rin$anova
  all_uncorrected_pvalues <- c(all_uncorrected_pvalues, res_rin$posthoc)
}

################################################################################
# 4. COMPILE ANOVA & APPLY GROUP-WISE FDR CORRECTION (Figure_5_6_All_Stats.R)
################################################################################

all_anova_df <- bind_rows(all_anova_results) %>%
  mutate(
    Model = Analysis,
    Term = Effect,
    F_value = `F value`,
    p_value = P_Value,
    Significance = Significant
  )

all_pvalues_df <- bind_rows(all_uncorrected_pvalues)
if (nrow(all_pvalues_df) > 0) {
  all_pvalues_df$p_value_FDR <- NA_real_
  for (grp in unique(all_pvalues_df$FDR_Group)) {
    idx <- which(all_pvalues_df$FDR_Group == grp)
    interaction_p <- unique(all_pvalues_df$Interaction_p[idx])[1]
    if (!is.na(interaction_p) && interaction_p < 0.05) {
      all_pvalues_df$p_value_FDR[idx] <- p.adjust(
        all_pvalues_df$p_value_uncorrected[idx],
        method = "fdr"
      )
    }
  }
  all_pvalues_df <- all_pvalues_df %>%
    mutate(
      Significant_Uncorrected = sig_func(p_value_uncorrected),
      Significant_FDR = sig_func(p_value_FDR)
    )
} else {
  all_pvalues_df <- data.frame(
    Analysis = character(0), Pathway = character(0), Comparison = character(0),
    Level = character(0), FDR_Group = character(0), estimate = numeric(0),
    SE = numeric(0), df = numeric(0), t_ratio = numeric(0),
    Main_Effect_p = numeric(0), Interaction_p = numeric(0),
    p_value_uncorrected = numeric(0), Significant_Uncorrected = character(0),
    p_value_FDR = numeric(0), Significant_FDR = character(0),
    stringsAsFactors = FALSE
  )
}

# Build Significance Markers table (matching Section 13 of Figure_5_6_All_Stats.R)
markers_list <- list()
unique_combos <- all_anova_df %>% select(Analysis, Pathway, Comparison) %>% distinct()
for (i in seq_len(nrow(unique_combos))) {
  combo <- unique_combos[i, ]
  comp_anova <- all_anova_df %>%
    filter(Analysis == combo$Analysis & Pathway == combo$Pathway & Comparison == combo$Comparison)
  main_term <- if (grepl("WT_vs_I80T", combo$Comparison)) "Genotype" else "Condition"
  main_row <- comp_anova %>% filter(Effect == main_term)
  main_p <- if (nrow(main_row) > 0) main_row$P_Value[1] else NA_real_
  inter_row <- comp_anova %>% filter(grepl(":", Effect))
  inter_p <- if (nrow(inter_row) > 0) inter_row$P_Value[1] else NA_real_

  sig_levels <- c()
  if (nrow(all_pvalues_df) > 0) {
    sig_levels <- all_pvalues_df %>%
      filter(Analysis == combo$Analysis & Pathway == combo$Pathway &
             Comparison == combo$Comparison & !is.na(p_value_FDR) & p_value_FDR < 0.05) %>%
      pull(Level)
  }
  main_sig <- ifelse(!is.na(main_p) && main_p < 0.05, "#", "")
  inter_sig <- ifelse(!is.na(inter_p) && inter_p < 0.05 && length(sig_levels) == 0, "!", "")

  markers_list[[length(markers_list) + 1]] <- data.frame(
    Analysis = combo$Analysis,
    Pathway = combo$Pathway,
    Comparison = combo$Comparison,
    Main_Effect_Marker = main_sig,
    Interaction_Marker = inter_sig,
    Significant_Levels_FDR = paste(sig_levels, collapse = ";"),
    Main_Effect_p = main_p,
    Interaction_p = inter_p,
    stringsAsFactors = FALSE
  )
}
markers_df <- bind_rows(markers_list)

################################################################################
# 5. ENDPOINT COMPARISONS (-100 mV, +100 mV, Outward Conductance, Delta Rin)
################################################################################

endpoint_specs <- list(
  # Main VC voltage endpoints (-100 mV and -60 mV, plus -50 mV companion)
  list(df = cell_df, col = "Pct_Block_m100", label = "% block -100 mV", voltage = -100, unit = "%"),
  list(df = cell_df, col = "Pct_Block_m60",  label = "% block -60 mV",  voltage = -60,  unit = "%"),
  list(df = cell_df, col = "Pct_Block_m50",  label = "% block -50 mV",  voltage = -50,  unit = "%"),
  list(df = cell_df, col = "Quin_Sens_I_m100_nA", label = "Quin-sens. I -100 mV (nA)", voltage = -100, unit = "nA"),
  list(df = cell_df, col = "Quin_Sens_I_m60_pA",  label = "Quin-sens. I -60 mV (pA)",  voltage = -60,  unit = "pA"),
  list(df = cell_df, col = "Quin_Sens_I_m50_pA",  label = "Quin-sens. I -50 mV (pA)",  voltage = -50,  unit = "pA"),
  list(df = cell_df, col = "Pct_Block_p100", label = "% block +100 mV", voltage = 100, unit = "%"),
  list(df = cell_df, col = "Quin_Sens_I_p100_nA", label = "Quin-sens. I +100 mV (nA)", voltage = 100, unit = "nA"),
  list(df = cell_df, col = "Outward_Slope_Conductance_0_to_100_nS", label = "Outward conductance 0 to +100 mV (nS)", voltage = NA, unit = "nS"),
  # Optional / secondary VC summaries (slope conductance, subthreshold window mean, GHK permeability)
  list(df = cell_df, col = "Quin_Sens_G_hyp_nS", label = "Quin-sens. slope conductance -100 to -80 mV (nS)", voltage = NA, unit = "nS"),
  list(df = cell_df, col = "Quin_Sens_I_m70_m50_pA", label = "Quin-sens. I -70 to -50 mV (pA)", voltage = NA, unit = "pA"),
  list(df = cell_df, col = "GHK_P_K_1e12_cm3_s", label = "GHK K+ permeability (1e-12 cm3/s)", voltage = NA, unit = "1e-12 cm3/s")
)
if (file.exists(rin_file)) {
  endpoint_specs[[length(endpoint_specs) + 1]] <- list(
    df = rin_df, col = "Delta.Rin..MOhm.", label = "Delta Rin (-50 pA step, MOhm)", voltage = NA, unit = "MOhm"
  )
  endpoint_specs[[length(endpoint_specs) + 1]] <- list(
    df = rin_df, col = "Pct_Delta_Rin", label = "% Delta Rin (-50 pA step, %)", voltage = NA, unit = "%"
  )
}

endpoint_rows <- list()
for (spec in endpoint_specs) {
  src_df <- spec$df
  col <- spec$col
  wt <- src_df %>% filter(Genotype == "WT") %>% pull(all_of(col))
  mut <- src_df %>% filter(Genotype == "I80T/+") %>% pull(all_of(col))
  wt <- wt[!is.na(wt)]
  mut <- mut[!is.na(mut)]

  # Within-genotype Wilcoxon signed-rank vs 0
  for (g_info in list(list(g = "WT", x = wt), list(g = "I80T/+", x = mut))) {
    x <- g_info$x
    w <- suppressWarnings(wilcox.test(x, mu = 0, exact = TRUE))
    endpoint_rows[[length(endpoint_rows) + 1]] <- data.frame(
      Measure = spec$label,
      Voltage_mV = spec$voltage,
      Comparison = paste0(g_info$g, " vs 0"),
      Test = "Wilcoxon signed-rank",
      n = as.character(length(x)),
      WT_Mean = ifelse(g_info$g == "WT", mean(x), NA_real_),
      WT_SEM = ifelse(g_info$g == "WT", sd(x) / sqrt(length(x)), NA_real_),
      I80T_Mean = ifelse(g_info$g == "I80T/+", mean(x), NA_real_),
      I80T_SEM = ifelse(g_info$g == "I80T/+", sd(x) / sqrt(length(x)), NA_real_),
      Mean_SEM_Summary = sprintf("%.3f +/- %.3f", mean(x), sd(x) / sqrt(length(x))),
      Statistic = as.numeric(w$statistic),
      df = NA_real_,
      p_value = as.numeric(w$p.value),
      Significance = sig_func(w$p.value),
      stringsAsFactors = FALSE
    )
  }

  # Between-genotype Mann-Whitney U test
  mw <- suppressWarnings(wilcox.test(wt, mut, exact = TRUE))
  endpoint_rows[[length(endpoint_rows) + 1]] <- data.frame(
    Measure = spec$label,
    Voltage_mV = spec$voltage,
    Comparison = "WT vs I80T/+",
    Test = "Mann-Whitney U",
    n = sprintf("%d vs %d", length(wt), length(mut)),
    WT_Mean = mean(wt),
    WT_SEM = sd(wt) / sqrt(length(wt)),
    I80T_Mean = mean(mut),
    I80T_SEM = sd(mut) / sqrt(length(mut)),
    Mean_SEM_Summary = sprintf("%.3f vs %.3f", mean(wt), mean(mut)),
    Statistic = as.numeric(mw$statistic),
    df = NA_real_,
    p_value = as.numeric(mw$p.value),
    Significance = sig_func(mw$p.value),
    stringsAsFactors = FALSE
  )

  # Between-genotype Animal-nested LME via lme4::lmer: val ~ Genotype + (1 | Animal)
  # Satterthwaite t-test via emmeans(m, pairwise ~ Genotype, lmer.df = "satterthwaite")
  sub_df <- src_df %>%
    select(Animal, Genotype, val = all_of(col)) %>%
    filter(!is.na(val))
  lme_ep <- tryCatch({
    m <- suppressMessages(lmer(val ~ Genotype + (1 | Animal), data = sub_df, REML = TRUE))
    em <- as.data.frame(summary(emmeans(m, pairwise ~ Genotype, lmer.df = "satterthwaite")$contrasts, adjust = "none"))
    list(stat = -as.numeric(em$t.ratio[1]),
         df = as.numeric(em$df[1]),
         p = as.numeric(em$p.value[1]))
  }, error = function(e) list(stat = NA_real_, df = NA_real_, p = NA_real_))

  endpoint_rows[[length(endpoint_rows) + 1]] <- data.frame(
    Measure = spec$label,
    Voltage_mV = spec$voltage,
    Comparison = "WT vs I80T/+ (LME)",
    Test = "LME emmeans Satterthwaite t-test: val ~ Genotype + (1 | Animal)",
    n = sprintf("%d vs %d cells (%d mice)", length(wt), length(mut), length(unique(sub_df$Animal))),
    WT_Mean = mean(wt),
    WT_SEM = sd(wt) / sqrt(length(wt)),
    I80T_Mean = mean(mut),
    I80T_SEM = sd(mut) / sqrt(length(mut)),
    Mean_SEM_Summary = sprintf("%.3f vs %.3f", mean(wt), mean(mut)),
    Statistic = lme_ep$stat,
    df = lme_ep$df,
    p_value = lme_ep$p,
    Significance = sig_func(lme_ep$p),
    stringsAsFactors = FALSE
  )
}
endpoint_df <- bind_rows(endpoint_rows)

################################################################################
# 6. SAVE OUTPUTS
################################################################################

write.csv(all_anova_df, file.path(data_dir, paste0("R7_Quinidine_VC_All_Stats_ANOVA", tag, ".csv")), row.names = FALSE)
write.csv(all_anova_df, file.path(data_dir, paste0("R7_Quinidine_VC_LME_ANOVA", tag, ".csv")), row.names = FALSE)
write.csv(all_pvalues_df, file.path(data_dir, paste0("R7_Quinidine_VC_All_Stats_Uncorrected", tag, ".csv")), row.names = FALSE)
write.csv(all_pvalues_df, file.path(data_dir, paste0("R7_Quinidine_VC_All_Stats_FDR_Corrected", tag, ".csv")), row.names = FALSE)
write.csv(all_pvalues_df, file.path(data_dir, paste0("R7_Quinidine_VC_IV_PostHoc_FDR", tag, ".csv")), row.names = FALSE)
write.csv(markers_df, file.path(data_dir, paste0("R7_Quinidine_VC_Significance_Markers", tag, ".csv")), row.names = FALSE)
write.csv(endpoint_df, file.path(data_dir, paste0("R7_Quinidine_VC_Endpoint_Stats", tag, ".csv")), row.names = FALSE)

cat("--- LME ANOVA (lmerTest Type III, formula: Y ~ Genotype + Genotype * Voltage_Factor + (1 | Animal) + (1 | Subject)) ---\n")
print(all_anova_df %>% select(Analysis, Comparison, Effect, NumDF, DenDF, F_value, P_Value, Significant) %>%
        mutate(NumDF = round(NumDF, 1), DenDF = round(DenDF, 1), F_value = round(F_value, 3), P_Value = round(P_Value, 4)))

cat("\n--- Significance Markers ---\n")
print(markers_df %>% mutate(Main_Effect_p = round(Main_Effect_p, 4), Interaction_p = round(Interaction_p, 4)))

cat("\n--- Endpoint Comparisons ---\n")
print(endpoint_df %>% select(Measure, Comparison, Test, n, Mean_SEM_Summary, p_value, Significance) %>%
        mutate(p_value = round(p_value, 4)))
