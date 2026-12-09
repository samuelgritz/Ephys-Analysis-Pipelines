#!/usr/bin/env Rscript
################################################################################
# lme_helpers.R
# Shared Linear Mixed-Effects (LME) modeling helpers for all GNB1 paper figures.
#
# Methodological conventions (per Ben Bolker's GLMM FAQ:
#   https://bbolker.github.io/mixedmodels-misc/glmmFAQ.html):
#   1. Repeated measurements per cell (multiple ISIs, currents, voltages,
#      cycles, Sholl radii, or paired Before vs After drug on the same cell):
#        response ~ FixedEffects + (1 | Animal) + (1 | Subject)
#      Random intercepts only (NO random slopes). Because Subject (Cell_ID)
#      labels are globally unique across Animals, (1 | Animal) + (1 | Subject)
#      is mathematically identical to (1 | Animal/Subject) in lme4.
#   2. Single measurement per cell (e.g., somatic Rin, FI midpoint, AP/AHP,
#      unitary EPSP, single plateau area, post-minus-pre Delta, stim amplitude):
#        response ~ FixedEffects + (1 | Animal)
#      Cell-level random intercept is omitted because it is completely
#      confounded with residual variance when there is 1 obs per cell.
#   3. Single measurement per independent animal (e.g., 1 obs/mouse behavior):
#        lm(response ~ FixedEffects) with Type III ANOVA (car::Anova).
#   4. Omnibus inference: lmerTest::anova(model, type = 3) (Satterthwaite df).
#      Singular fits (isSingular(model)) are flagged transparently without
#      silently dropping the design-mandated random intercept.
#   5. Post-hoc comparisons: emmeans pairwise contrasts are strictly gated on
#      interaction significance (p < 0.05) for multi-factor models.
################################################################################

suppressPackageStartupMessages({
  library(tidyverse)
  library(lme4)
  library(lmerTest)
  library(emmeans)
  library(car)
})

# Keep emmeans Satterthwaite df consistent and quiet
emm_options(lmerTest.limit = 10000, pbkrtest.limit = 10000)

get_data_root <- function(subdir = "") {
  root <- if (dir.exists("paper_data")) "paper_data" else if (dir.exists("../paper_data")) "../paper_data" else stop("Cannot locate 'paper_data' directory.")
  if (nzchar(subdir)) file.path(root, subdir) else root
}

get_master_df_path <- function() {
  if (file.exists("master_df.csv")) return("master_df.csv")
  if (file.exists("../master_df.csv")) return("../master_df.csv")
  stop("Cannot locate 'master_df.csv'.")
}

derive_animal <- function(cell_id) {
  sub("_c[0-9]+$", "", trimws(as.character(cell_id)))
}

std_genotype <- function(x) {
  x <- trimws(as.character(x))
  ifelse(x %in% c("I80T/+", "I80T", "GNB1"), "GNB1", ifelse(x == "WT", "WT", x))
}

std_sex <- function(x) {
  x <- trimws(as.character(x))
  case_when(
    x %in% c("M", "Male", "male") ~ "M",
    x %in% c("F", "Female", "female") ~ "F",
    TRUE ~ NA_character_
  )
}

sig_stars <- function(p) {
  ifelse(is.na(p), "NA",
  ifelse(p < 0.001, "***",
  ifelse(p < 0.01, "**",
  ifelse(p < 0.05, "*", "ns"))))
}

fmt_f_stat <- function(fval, numdf, dendf) {
  if (is.na(fval) || is.na(numdf) || is.na(dendf)) return(NA_character_)
  sprintf("F(%d,%.1f)=%.4g", as.integer(round(numdf)), as.numeric(dendf), as.numeric(fval))
}

fmt_t_stat <- function(tval, df) {
  if (is.na(tval) || is.na(df)) return(NA_character_)
  sprintf("t(%.1f)=%.4g", as.numeric(df), as.numeric(tval))
}

# ------------------------------------------------------------------------------
# Single-factor LME: response ~ Genotype + (1 | Animal)
# For single observation per cell nested within Animal.
# ------------------------------------------------------------------------------
fit_lme_animal <- function(df, val_col, geno_col = "Genotype", animal_col = "Animal",
                           group_levels = c("WT", "GNB1")) {
  d <- df %>%
    transmute(
      Y = suppressWarnings(as.numeric(.data[[val_col]])),
      Genotype = factor(std_genotype(.data[[geno_col]]), levels = group_levels),
      Animal = factor(as.character(.data[[animal_col]]))
    ) %>%
    filter(!is.na(Y), !is.na(Genotype), !is.na(Animal))

  g1 <- d$Y[d$Genotype == group_levels[1]]
  g2 <- d$Y[d$Genotype == group_levels[2]]
  n1 <- length(g1); n2 <- length(g2)
  a1 <- length(unique(d$Animal[d$Genotype == group_levels[1]]))
  a2 <- length(unique(d$Animal[d$Genotype == group_levels[2]]))

  out <- list(
    n_wt = n1, n_mut = n2, anim_wt = a1, anim_mut = a2,
    mean_wt = if (n1 > 0) mean(g1) else NA_real_,
    sem_wt  = if (n1 > 1) sd(g1) / sqrt(n1) else NA_real_,
    mean_mut = if (n2 > 0) mean(g2) else NA_real_,
    sem_mut  = if (n2 > 1) sd(g2) / sqrt(n2) else NA_real_,
    test = "LME Satterthwaite t-test (1 | Animal)",
    beta = NA_real_, se = NA_real_, t_value = NA_real_,
    f_value = NA_real_, num_df = NA_real_, den_df = NA_real_,
    p_value = NA_real_, significance = "NA",
    stat_str = NA_character_, singular = NA, note = ""
  )

  if (n1 < 2 || n2 < 2 || length(unique(d$Animal)) < 3) {
    out$note <- "Insufficient sample size or animals"
    return(out)
  }

  # If every animal has only 1 observation, (1 | Animal) is unidentifiable -> lm t-test
  if (length(unique(d$Animal)) == nrow(d)) {
    fit <- lm(Y ~ Genotype, data = d)
    co <- summary(fit)$coefficients
    row_g <- grep("^Genotype", rownames(co))[1]
    out$test <- "Linear Model t-test (1 obs/animal)"
    out$beta <- co[row_g, "Estimate"]
    out$se   <- co[row_g, "Std. Error"]
    out$t_value <- co[row_g, "t value"]
    out$f_value <- out$t_value^2
    out$num_df  <- 1
    out$den_df  <- df.residual(fit)
    out$p_value <- co[row_g, "Pr(>|t|)"]
    out$significance <- sig_stars(out$p_value)
    out$stat_str <- fmt_t_stat(out$t_value, out$den_df)
    out$singular <- FALSE
    out$note <- "1 obs per animal; random intercept unidentifiable (Bolker GLMM FAQ)"
    return(out)
  }

  fit <- tryCatch(
    suppressMessages(lmer(Y ~ Genotype + (1 | Animal), data = d, REML = TRUE)),
    error = function(e) NULL
  )
  if (is.null(fit)) {
    out$note <- "lmer failed to converge"
    return(out)
  }

  # Satterthwaite t-test via emmeans(fit, pairwise ~ Genotype, lmer.df = "satterthwaite")
  # (Mathematically identical to summary(fit) and 1-df Type III F-test; unified emmeans framework)
  em <- as.data.frame(summary(emmeans(fit, pairwise ~ Genotype, lmer.df = "satterthwaite")$contrasts, adjust = "none"))
  out$test    <- "LME emmeans Satterthwaite t-test (1 | Animal)"
  out$beta    <- -as.numeric(em$estimate[1])  # GNB1 - WT
  out$se      <- as.numeric(em$SE[1])
  out$t_value <- -as.numeric(em$t.ratio[1])   # GNB1 - WT
  out$f_value <- out$t_value^2
  out$num_df  <- 1
  out$den_df  <- as.numeric(em$df[1])
  out$p_value <- as.numeric(em$p.value[1])
  out$significance <- sig_stars(out$p_value)
  out$stat_str <- fmt_t_stat(out$t_value, out$den_df)
  out$singular <- isSingular(fit)
  if (isTRUE(out$singular)) {
    out$note <- "Singular fit (Animal variance at boundary 0; random intercept retained per design)"
  }
  out$model <- fit
  out
}

# ------------------------------------------------------------------------------
# Single-factor LM: response ~ Genotype (for 1 observation per animal behavior)
# ------------------------------------------------------------------------------
fit_lm_1way <- function(df, val_col, geno_col = "Genotype", group_levels = c("WT", "GNB1")) {
  d <- df %>%
    transmute(
      Y = suppressWarnings(as.numeric(.data[[val_col]])),
      Genotype = factor(std_genotype(.data[[geno_col]]), levels = group_levels)
    ) %>%
    filter(!is.na(Y), !is.na(Genotype))

  g1 <- d$Y[d$Genotype == group_levels[1]]
  g2 <- d$Y[d$Genotype == group_levels[2]]
  n1 <- length(g1); n2 <- length(g2)

  out <- list(
    n_wt = n1, n_mut = n2, anim_wt = n1, anim_mut = n2,
    mean_wt = if (n1 > 0) mean(g1) else NA_real_,
    sem_wt  = if (n1 > 1) sd(g1) / sqrt(n1) else NA_real_,
    mean_mut = if (n2 > 0) mean(g2) else NA_real_,
    sem_mut  = if (n2 > 1) sd(g2) / sqrt(n2) else NA_real_,
    test = "Linear Model Type III ANOVA (1 obs/animal)",
    f_value = NA_real_, num_df = NA_real_, den_df = NA_real_,
    p_value = NA_real_, significance = "NA",
    stat_str = NA_character_, singular = FALSE,
    note = "1 obs per animal; no nested random factor applicable"
  )
  if (n1 < 2 || n2 < 2) return(out)

  fit <- lm(Y ~ Genotype, data = d)
  anv <- car::Anova(fit, type = 3)
  out$f_value <- anv["Genotype", "F value"]
  out$num_df  <- anv["Genotype", "Df"]
  out$den_df  <- anv["Residuals", "Df"]
  out$p_value <- anv["Genotype", "Pr(>F)"]
  out$significance <- sig_stars(out$p_value)
  out$stat_str <- fmt_f_stat(out$f_value, out$num_df, out$den_df)
  out$model <- fit
  out
}

# ------------------------------------------------------------------------------
# Two-factor LME with interaction-gated emmeans post-hoc:
#   repeated = TRUE  -> Y ~ Factor1 * Factor2 + (1 | Animal) + (1 | Subject)
#   repeated = FALSE -> Y ~ Factor1 * Factor2 + (1 | Animal)
#   animal_only_rm = TRUE -> Y ~ Factor1 * Factor2 + (1 | Animal)
#                            (for longitudinal animal-level data, e.g. weights/OLM/DVC)
#   lm_only = TRUE   -> lm(Y ~ Factor1 * Factor2) (1 obs/animal, e.g. behavior x Sex)
# ------------------------------------------------------------------------------
fit_lme_2way <- function(df, val_col, f1_col, f2_col,
                         animal_col = "Animal", subject_col = "Subject",
                         repeated = FALSE, animal_only_rm = FALSE, lm_only = FALSE,
                         posthoc_adjust = "BH") {
  cols <- c(val_col, f1_col, f2_col)
  if (!lm_only) cols <- c(cols, animal_col)
  if (repeated && !animal_only_rm && !lm_only) cols <- c(cols, subject_col)

  d <- df %>%
    select(all_of(cols)) %>%
    rename(Y = all_of(val_col), F1 = all_of(f1_col), F2 = all_of(f2_col)) %>%
    mutate(
      Y = suppressWarnings(as.numeric(Y)),
      F1 = as.factor(F1),
      F2 = as.factor(F2)
    ) %>%
    filter(!is.na(Y), !is.na(F1), !is.na(F2))

  if (!lm_only) {
    d <- d %>% rename(Animal = all_of(animal_col)) %>% mutate(Animal = as.factor(Animal)) %>% filter(!is.na(Animal))
  }
  if (repeated && !animal_only_rm && !lm_only) {
    d <- d %>% rename(Subject = all_of(subject_col)) %>% mutate(Subject = as.factor(Subject)) %>% filter(!is.na(Subject))
  }

  if (nrow(d) < 6 || nlevels(droplevels(d$F1)) < 2 || nlevels(droplevels(d$F2)) < 2) {
    return(list(anova = tibble(), posthoc = tibble(), singular = NA, interaction_p = NA_real_, model = NULL))
  }
  d$F1 <- droplevels(d$F1)
  d$F2 <- droplevels(d$F2)

  # Choose model
  use_lm <- lm_only || (!repeated && !animal_only_rm && length(unique(d$Animal)) == nrow(d))
  if (use_lm) {
    fit <- lm(Y ~ F1 * F2, data = d, contrasts = list(F1 = contr.sum, F2 = contr.sum))
    anv_raw <- car::Anova(fit, type = 3)
    anv_df <- as.data.frame(anv_raw)
    anv_df$Effect <- rownames(anv_df)
    den_df_lm <- anv_df$Df[anv_df$Effect == "Residuals"]
    anv_df <- anv_df %>%
      filter(Effect %in% c("F1", "F2", "F1:F2")) %>%
      transmute(
        Effect = case_when(
          Effect == "F1" ~ f1_col,
          Effect == "F2" ~ f2_col,
          Effect == "F1:F2" ~ paste0(f1_col, ":", f2_col),
          TRUE ~ Effect
        ),
        NumDF = Df, DenDF = den_df_lm, F_value = `F value`, P_Value = `Pr(>F)`,
        Significance = sig_stars(`Pr(>F)`),
        Stat_Str = mapply(fmt_f_stat, `F value`, Df, den_df_lm),
        Model_Type = "LM Type III ANOVA (1 obs/animal)",
        Singular = FALSE
      )
    is_sing <- FALSE
  } else {
    rhs <- if (repeated && !animal_only_rm) "F1 * F2 + (1 | Animal) + (1 | Subject)" else "F1 * F2 + (1 | Animal)"
    model_lbl <- if (repeated && !animal_only_rm) "LME (1 | Animal) + (1 | Subject)" else "LME (1 | Animal)"
    fit <- tryCatch(
      suppressMessages(lmer(as.formula(paste("Y ~", rhs)), data = d, REML = TRUE)),
      error = function(e) NULL
    )
    if (is.null(fit)) {
      return(list(anova = tibble(), posthoc = tibble(), singular = NA, interaction_p = NA_real_, model = NULL))
    }
    is_sing <- isSingular(fit)
    anv_df <- as.data.frame(anova(fit, type = 3))
    anv_df$Effect <- rownames(anv_df)
    anv_df <- anv_df %>%
      transmute(
        Effect = case_when(
          Effect == "F1" ~ f1_col,
          Effect == "F2" ~ f2_col,
          Effect == "F1:F2" ~ paste0(f1_col, ":", f2_col),
          TRUE ~ Effect
        ),
        NumDF = NumDF, DenDF = DenDF, F_value = `F value`, P_Value = `Pr(>F)`,
        Significance = sig_stars(`Pr(>F)`),
        Stat_Str = mapply(fmt_f_stat, `F value`, NumDF, DenDF),
        Model_Type = model_lbl,
        Singular = is_sing
      )
  }

  int_name <- paste0(f1_col, ":", f2_col)
  int_p <- anv_df$P_Value[anv_df$Effect == int_name]
  int_p <- if (length(int_p) == 1) int_p else NA_real_

  # Interaction-gated emmeans post-hoc (both directions: F1 | F2 and F2 | F1)
  posthoc_df <- tibble()
  if (!is.na(int_p) && int_p < 0.05) {
    ph1 <- tryCatch({
      em <- emmeans(fit, pairwise ~ F1 | F2)
      c1 <- as.data.frame(summary(em$contrasts, adjust = "none"))
      c1$p_adj <- p.adjust(c1$p.value, method = posthoc_adjust)
      c1 %>% transmute(
        Direction = paste0(f1_col, " within ", f2_col),
        Stratum = as.character(F2),
        Contrast = as.character(contrast),
        Estimate = estimate, SE = SE, df = df, t_ratio = t.ratio,
        p_uncorrected = p.value, p_adjusted = p_adj,
        Adjust_Method = posthoc_adjust,
        Significance = sig_stars(p_adj),
        Stat_Str = mapply(fmt_t_stat, t.ratio, df)
      )
    }, error = function(e) tibble())

    ph2 <- tryCatch({
      em <- emmeans(fit, pairwise ~ F2 | F1)
      c2 <- as.data.frame(summary(em$contrasts, adjust = "none"))
      c2$p_adj <- p.adjust(c2$p.value, method = posthoc_adjust)
      c2 %>% transmute(
        Direction = paste0(f2_col, " within ", f1_col),
        Stratum = as.character(F1),
        Contrast = as.character(contrast),
        Estimate = estimate, SE = SE, df = df, t_ratio = t.ratio,
        p_uncorrected = p.value, p_adjusted = p_adj,
        Adjust_Method = posthoc_adjust,
        Significance = sig_stars(p_adj),
        Stat_Str = mapply(fmt_t_stat, t.ratio, df)
      )
    }, error = function(e) tibble())

    posthoc_df <- bind_rows(ph1, ph2)
  }

  list(anova = anv_df, posthoc = posthoc_df, singular = is_sing,
       interaction_p = int_p, model = fit, data = d)
}

