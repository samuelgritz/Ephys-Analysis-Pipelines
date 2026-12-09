#!/usr/bin/env Rscript
################################################################################
# GIRK_stats.R
# Combined 3-way GIRK Pharmacology LME (ML297 & ETX Before vs After)
#
# MODEL (repeated measurements per cell, random intercepts only):
#   Plateau_Area ~ Genotype * Drug * Condition + (1 | Animal) + (1 | Subject)
#   Type III ANOVA (lmerTest) + interaction-gated emmeans post-hoc.
################################################################################

source(if (file.exists("R_scripts/lme_helpers.R")) "R_scripts/lme_helpers.R" else "lme_helpers.R")

possible_paths <- c(
  "R_scripts/GIRK_df.csv",
  "paper_data/Plateau_data/GIRK_df.csv",
  "GIRK_df.csv",
  "../paper_data/Plateau_data/GIRK_df.csv",
  "../R_scripts/GIRK_df.csv"
)
file_path <- possible_paths[file.exists(possible_paths)][1]
if (is.na(file_path)) stop("Could not find GIRK_df.csv")

raw_df <- read.csv(file_path, stringsAsFactors = FALSE) %>%
  mutate(
    Subject = factor(Subject),
    Animal = factor(derive_animal(Subject)),
    Genotype = factor(std_genotype(Genotype), levels = c("WT", "GNB1")),
    Drug = factor(Drug),
    Condition = factor(Condition, levels = c("Before", "After"))
  )

cat("N subjects (cells):", nlevels(raw_df$Subject), "| N animals:", nlevels(raw_df$Animal), "\n")

mod_lme <- lmer(Plateau_Area ~ Genotype * Drug * Condition + (1 | Animal) + (1 | Subject),
                data = raw_df, REML = TRUE)
if (isSingular(mod_lme)) cat("[Note] Singular fit in GIRK 3-way LME; retaining design-mandated random intercepts.\n")

anv <- anova(mod_lme, type = 3)
cat("\n=== Type III ANOVA (lmerTest, Satterthwaite df) ===\n")
print(anv)

# Gate post-hoc on 3-way or 2-way Genotype:Condition / Drug:Condition interaction
int_terms <- grep("Condition", rownames(anv), value = TRUE)
int_terms <- int_terms[grepl(":", int_terms)]
any_int_sig <- any(anv[int_terms, "Pr(>F)"] < 0.05, na.rm = TRUE)

if (any_int_sig) {
  cat("\n=== Interaction significant -> emmeans within-group contrasts (After vs Before) ===\n")
  emm_means <- emmeans(mod_lme, pairwise ~ Condition | Genotype * Drug)
  contrasts_df <- as.data.frame(summary(emm_means$contrasts, adjust = "none")) %>%
    mutate(
      p_FDR = p.adjust(p.value, method = "BH"),
      significance = sig_stars(p_FDR),
      Type = "Within_Group_Change"
    )
  print(contrasts_df)

  out_dir <- if (dir.exists("R_scripts")) "R_scripts" else "."
  write.csv(contrasts_df, file.path(out_dir, "GIRK_PostHoc_Stats.csv"), row.names = FALSE)
  cat("✓ Saved:", file.path(out_dir, "GIRK_PostHoc_Stats.csv"), "\n")
} else {
  cat("\nNo Condition interaction reached p < 0.05; skipping post-hoc.\n")
}
