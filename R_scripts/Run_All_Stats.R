#!/usr/bin/env Rscript
################################################################################
# Run_All_Stats.R
# Master runner for all GNB1 manuscript LME statistical analyses.
#
# Standardizes all analyses per Ben Bolker's GLMM FAQ:
#   - Repeated measures per cell:  + (1 | Animal) + (1 | Subject)
#   - Single measurement per cell: + (1 | Animal)
#   - 1 observation per animal:    lm() Type III ANOVA
#   - Interaction-gated emmeans post-hoc (p < 0.05) across all multi-factor models.
#
# Run from repo root:
#   Rscript R_scripts/Run_All_Stats.R
################################################################################

scripts <- c(
  "R_scripts/Figure_2_Intrinsic_Physiology_Stats.R",
  "R_scripts/FI_ISI_Comprehensive_Stats.R",
  "R_scripts/Figure_3_Morphology_Stats.R",
  "R_scripts/Figure_4_Unitary_EI_Stats.R",
  "R_scripts/Figure_5_6_All_Stats.R",
  "R_scripts/Figure_7_Dendritic_Excitability_Stats.R",
  "R_scripts/Figure_8_stats.R",
  "R_scripts/Figure_Baclofen_FI_Stats.R",
  "R_scripts/GIRK_stats.R",
  "R_scripts/Figure_R7_Quinidine_VC_Stats.R",
  "R_scripts/Revision_Figures_LME_Stats.R",
  "R_scripts/Sex_Stratified_Stats.R",
  "R_scripts/Age_Stratified_Ephys_Stats.R",
  "R_scripts/Age_Continuous_Ephys_Stats.R"
)

cat("================================================================================\n")
cat("RUNNING ALL GNB1 LME STATISTICAL SCRIPTS (", length(scripts), " scripts)\n", sep = "")
cat("================================================================================\n\n")

failed <- character(0)
for (s in scripts) {
  cat("\n>>> Running:", s, "\n")
  res <- system2(R.home("bin/Rscript"), args = s)
  if (res != 0) {
    cat("!!! FAILED:", s, "(exit code", res, ")\n")
    failed <- c(failed, s)
  } else {
    cat("✓ OK:", s, "\n")
  }
}

cat("\n================================================================================\n")
if (length(failed) == 0) {
  cat("ALL ", length(scripts), " STATISTICAL SCRIPTS COMPLETED SUCCESSFULLY!\n", sep = "")
} else {
  cat("FAILED SCRIPTS (", length(failed), "):\n", sep = "")
  cat(paste(" -", failed), sep = "\n")
  quit(status = 1)
}
cat("================================================================================\n")

