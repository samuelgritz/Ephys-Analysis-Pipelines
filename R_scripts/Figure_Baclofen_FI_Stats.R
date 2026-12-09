# Figure 5 Baclofen FI Difference Statistics
# Analysis: Repeated Measures ANOVA (Genotype x Current) on Firing Rate Reduction

# Load Data using Base R
data_path <- "../paper_data/gabab_analysis/Baclofen_FI_Difference.csv"
if (!file.exists(data_path)) {
  data_path <- "paper_data/gabab_analysis/Baclofen_FI_Difference.csv" # Fallback
}
if (!file.exists(data_path)) {
  data_path <- "../paper_data/gabab_analysis/exploratory/Baclofen_FI_Difference.csv" # Exploratory fallback
}
if (!file.exists(data_path)) {
  data_path <- "paper_data/gabab_analysis/exploratory/Baclofen_FI_Difference.csv" # Exploratory fallback
}

if (!file.exists(data_path)) {
  stop(paste("Error: Data file not found at", data_path))
}

df <- read.csv(data_path)

cat("==============================================================================\n")
cat("Figure 5: Baclofen-Induced Reduction Stats (R Script)\n")
cat("==============================================================================\n")
cat(paste("Total Data Points:", nrow(df), "\n"))
cat(paste("Unqiue Cells:", length(unique(df$Cell_ID)), "\n"))

# Ensure factors
df$Genotype <- factor(df$Genotype, levels = c("WT", "GNB1"))
df$Current_pA_Factor <- factor(df$Current_pA)
df$Subject <- factor(df$Cell_ID)
# Derive Animal from Cell_ID: strip _cN suffix (each date = one mouse)
df$Animal <- factor(sub("_c[0-9]+$", "", as.character(df$Cell_ID)))

cat(paste("Unique Animals:", length(unique(df$Animal)), "\n"))

# Try using lmerTest for Mixed Model (Preferred)
use_lmer <- FALSE
if (require("lmerTest", quietly = TRUE)) {
  use_lmer <- TRUE
  cat("\n[Method] Using Linear Mixed-Effects Model (lmerTest)...\n")
  
  model <- lmer(Difference_FR ~ Genotype * Current_pA_Factor + (1 | Animal) + (1 | Subject), data = df)
  if (lme4::isSingular(model)) cat("  [Note] Singular fit for Baclofen FI LME; keeping design-mandated random intercepts.\n")
  
  cat("\n--- ANOVA Table (Type III) ---\n")
  ano <- anova(model, type = 3)
  print(ano)
  
  # Save
  output_dir <- dirname(data_path)
  write.csv(as.data.frame(ano), file.path(output_dir, "Figure_5_FI_Stats_R_LMM.csv"))
  
  # Interaction-gated post-hoc pairwise comparisons using emmeans
  int_row <- grep(":", rownames(ano))
  int_p <- if (length(int_row) > 0) ano[int_row[1], "Pr(>F)"] else NA
  if (require("emmeans", quietly = TRUE) && !is.na(int_p) && int_p < 0.05) {
    cat(sprintf("\n--- Interaction Significant (p = %.4g) -> Post-Hoc Tests (Pairwise Genotype by Current) ---\n", int_p))
    emm <- emmeans(model, ~ Genotype | Current_pA_Factor)
    posthoc <- pairs(emm)
    posthoc_adj <- summary(posthoc, by = NULL, adjust = "holm")
    print(posthoc_adj)
    write.csv(as.data.frame(posthoc_adj), file.path(output_dir, "Figure_5_FI_PostHoc_Stats.csv"), row.names = FALSE)
    cat("\n✓ Post-Hoc Stats saved to:", file.path(output_dir, "Figure_5_FI_PostHoc_Stats.csv"), "\n")
  } else if (!is.na(int_p) && int_p >= 0.05) {
    cat(sprintf("\n--- Interaction NOT significant (p = %.4f) -> Skipping post-hoc tests ---\n", int_p))
  } else {
    cat("\n⚠ 'emmeans' package not installed. Skipping post-hoc tests.\n")
  }
  
} else {
  cat("\n[Method] 'lmerTest' not found. Using Standard ANOVA (aov)...\n")
  cat("NOTE: aov() does not support nested Animal/Subject random effects.\n")
  cat("Model: Difference ~ Genotype * Current\n")
  
  # Repeated Measures ANOVA
  # Error term (Subject/Current_pA_Factor) accounts for repeated measures
  # model <- aov(Difference_FR ~ Genotype * Current_pA_Factor + Error(Subject/Current_pA_Factor), data = df)
  
  cat("\n--- ANOVA Summary ---\n")
  #do an anova on the model with no error term
  model2 <- aov(Difference_FR ~ Genotype * Current_pA_Factor, data = df)
  print(anova(model2))
  


  
  # Extract p-values for CSV saving (Basic extraction)
  output_dir <- dirname(data_path)
  outfile <- file.path(output_dir, "Figure_5_FI_Stats_R_ANOVA.txt")
  
  capture.output(summary(model), file = outfile)
  cat(paste("\nStats summary saved to:", outfile, "\n"))
}

cat("\n==============================================================================\n")

