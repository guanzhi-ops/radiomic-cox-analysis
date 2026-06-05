# =============================================================================
# Cox Proportional Hazards Survival Modeling Pipeline
# =============================================================================
# Purpose : Univariable screening, correlation-based preselection,
#           bootstrap forward selection, and model evaluation (C-index +
#           calibration) on multiply-imputed datasets.
# Requires: dplyr, survival, riskRegression, ggplot2, ResourceSelection
# =============================================================================

library(dplyr)
library(survival)
library(riskRegression)
library(ggplot2)

# =============================================================================
# 0.  USER-DEFINED INPUTS
#     Adjust these before running the script.
# =============================================================================

# Path to your imputed training/test data (list of data frames)
path_train <- "path/to/imp_data_train.rdata"   # object: imp_data_train
path_test  <- "path/to/imp_data_test.rdata"    # object: imp_data_test

# Survival endpoint (time variable and binary event indicator)
endpoint_time   <- "TIME"    # e.g. "OS", "PFS", "LRFS", "DMFS"
endpoint_status <- "STATUS"  # e.g. "Survival.status", "Distance.Metastasis"

# Columns that are NOT candidate predictors (IDs, other endpoints, dates …)
exclude_vars <- c(
  "Patient.ID",
  "Stage", "M",
  "Date",
  "OS", "Survival.status",
  "DMFS", "Distance.Metastasis",
  "PFS", "Progression.Free.Survival",
  "LRFS", "Local.Relapse"
)

# Categorical variables among the candidates
categorical_vars <- c("T_stage", "N_stage", "Sex", "PS_score", "EBV_group")

# Variables to force into every model during forward selection
# (e.g. established clinical predictors)
forced_vars <- c("Age", "N_stage", "Volume", "Pack_year")

# Number of imputed datasets and bootstrap iterations
n_imputations  <- 10
n_bootstraps   <- 1000

# Correlation threshold for preselection
cor_threshold <- 0.8

# Time horizon for calibration plot (in the same units as endpoint_time)
calibration_time <- 60   # e.g. 60 months

# =============================================================================
# 1.  LOAD AND PREPROCESS IMPUTED DATASETS
# =============================================================================

load(path_train)   # loads imp_data_train
load(path_test)    # loads imp_data_test

# Helper: recode and factorize categorical variables.
# Adapt the ifelse rules to match your own coding scheme.
preprocess_dataset <- function(df) {
  
  # Example recoding — replace with recoding appropriate for your variables
  df$T_stage  <- factor(ifelse(df$T_stage  %in% 1:3, 1, 2))
  df$N_stage  <- factor(ifelse(df$N_stage  %in% 0:2, 1, 2))
  df$PS_score <- factor(ifelse(df$PS_score == 0,     1, 2))
  df$EBV_group <- factor(ifelse(df$EBV_continuous < YOUR_CUTOFF, 1, 2))
  
  df
}

imp_data_train <- lapply(imp_data_train, preprocess_dataset)
imp_data_test  <- lapply(imp_data_test,  preprocess_dataset)


# =============================================================================
# 2.  UNIVARIABLE COX ANALYSIS ACROSS ALL IMPUTED DATASETS
# =============================================================================

# Identify candidate variables
candidates <- setdiff(colnames(imp_data_train[[1]]), exclude_vars)

# Fit one univariable Cox model per candidate per imputed dataset;
# collect coefficient, HR, 95 % CI, and Wald p-value.
run_univariate <- function(dataset, candidates, time_var, status_var) {
  results <- data.frame(
    variable = candidates,
    coef     = NA_real_,
    HR       = NA_real_,
    lower    = NA_real_,
    upper    = NA_real_,
    p.value  = NA_real_
  )
  
  for (i in seq_along(candidates)) {
    frm <- as.formula(paste0("Surv(", time_var, ", ", status_var, ") ~ ",
                             candidates[i]))
    fit <- tryCatch(
      coxph(frm, data = dataset),
      error = function(e) NULL
    )
    if (is.null(fit)) next
    
    s <- summary(fit)
    # Only store the first coefficient (handles binary/factor with 2 levels)
    results$p.value[i] <- signif(s$wald["pvalue"], 6)
    results$coef[i]    <- signif(s$coef[1, 1], 2)
    results$HR[i]      <- signif(s$coef[1, 2], 4)
    results$lower[i]   <- signif(s$conf.int[1, "lower .95"], 4)
    results$upper[i]   <- signif(s$conf.int[1, "upper .95"], 4)
  }
  results
}

univar_list <- lapply(imp_data_train, run_univariate,
                      candidates  = candidates,
                      time_var    = endpoint_time,
                      status_var  = endpoint_status)

# Pool results by averaging across imputed datasets (simple Rubin's approach)
pool_univariate <- function(result_list, candidates) {
  pooled <- data.frame(variable  = candidates,
                       mean_coef = NA_real_,
                       mean_HR   = NA_real_,
                       mean_lower = NA_real_,
                       mean_upper = NA_real_,
                       mean_p     = NA_real_)
  
  for (i in seq_along(candidates)) {
    var <- candidates[i]
    get_col <- function(lst, col)
      sapply(lst, function(df) df[df$variable == var, col])
    
    pooled$mean_coef[i]  <- mean(get_col(result_list, "coef"),  na.rm = TRUE)
    pooled$mean_HR[i]    <- mean(get_col(result_list, "HR"),    na.rm = TRUE)
    pooled$mean_lower[i] <- mean(get_col(result_list, "lower"), na.rm = TRUE)
    pooled$mean_upper[i] <- mean(get_col(result_list, "upper"), na.rm = TRUE)
    pooled$mean_p[i]     <- mean(get_col(result_list, "p.value"), na.rm = TRUE)
  }
  pooled
}

univar_pooled <- pool_univariate(univar_list, candidates)
print(univar_pooled)


# =============================================================================
# 3.  PRESELECTION: REMOVE HIGHLY CORRELATED VARIABLES
# =============================================================================

# Convert factor columns to numeric for correlation calculation
to_numeric_df <- function(df) {
  df[] <- lapply(df, function(x) as.numeric(as.character(x)))
  df
}

dataset_num <- to_numeric_df(imp_data_train[[1]][candidates])
cor_mat     <- cor(dataset_num, use = "pairwise.complete.obs")

# Of each correlated pair, drop the one with the smaller |coefficient|
vars_to_remove <- character(0)

for (i in 1:(nrow(cor_mat) - 1)) {
  for (j in (i + 1):nrow(cor_mat)) {
    if (abs(cor_mat[i, j]) > cor_threshold) {
      v1 <- rownames(cor_mat)[i]
      v2 <- rownames(cor_mat)[j]
      coef_v1 <- abs(univar_pooled$mean_coef[univar_pooled$variable == v1])
      coef_v2 <- abs(univar_pooled$mean_coef[univar_pooled$variable == v2])
      vars_to_remove <- c(vars_to_remove,
                          if (coef_v1 < coef_v2) v1 else v2)
    }
  }
}

vars_to_remove   <- unique(vars_to_remove)
candidates_final <- setdiff(candidates, vars_to_remove)

cat("Variables removed due to high correlation (>", cor_threshold, "):\n")
print(vars_to_remove)
cat("Remaining candidates:", length(candidates_final), "\n")


# =============================================================================
# 4.  BOOTSTRAP FORWARD SELECTION ON ONE IMPUTED DATASET
#     (repeat or loop over all imputed datasets as needed)
# =============================================================================

# Radiomics candidates passed to forward selection;
# forced_vars are included in every model but not selected.
radiomics_candidates <- setdiff(candidates_final, forced_vars)

dataset <- imp_data_train[[1]]
dataset$row_id <- seq_len(nrow(dataset))

V_1st <- list()
V_2nd <- list()
V_3rd <- list()

surv_formula_base <- paste0("Surv(", endpoint_time, ", ", endpoint_status, ") ~ ",
                            paste(forced_vars, collapse = " + "))

for (b in seq_len(n_bootstraps)) {
  if (b %% 100 == 0) cat(sprintf("Bootstrap %d / %d\n", b, n_bootstraps))
  
  boot_data <- dataset[sample(nrow(dataset), replace = TRUE), ]
  boot_data$row_id <- NULL
  
  # --- Univariable BIC ranking within bootstrap sample ---
  bic_vals <- setNames(rep(NA_real_, length(radiomics_candidates)),
                       radiomics_candidates)
  
  for (v in radiomics_candidates) {
    frm <- as.formula(paste(surv_formula_base, "+", v))
    fit <- tryCatch(coxph(frm, data = boot_data), error = function(e) NULL)
    if (!is.null(fit)) bic_vals[v] <- BIC(fit)
  }
  
  ranked <- names(sort(bic_vals))  # ascending BIC
  
  # --- Step 1: select the best single radiomics variable ---
  best1 <- ranked[1]
  frm1  <- as.formula(paste(surv_formula_base, "+", best1))
  M1    <- tryCatch(coxph(frm1, data = boot_data), error = function(e) NULL)
  if (is.null(M1)) next
  
  p1 <- tryCatch(summary(M1)$wald["pvalue"], error = function(e) NA_real_)
  if (is.na(p1) || p1 > 0.05) next
  
  BIC_current <- BIC(M1)
  selected    <- best1
  V_1st[[length(V_1st) + 1]] <- best1
  remaining   <- setdiff(ranked, best1)
  step        <- 2L
  
  # --- Steps 2+: greedy forward addition while BIC improves ---
  while (length(remaining) > 0) {
    candidate_bic <- vapply(remaining, function(v) {
      frm <- as.formula(paste(surv_formula_base, "+", selected, "+", v))
      fit <- tryCatch(coxph(frm, data = boot_data), error = function(e) NULL)
      if (is.null(fit)) return(Inf)
      bic  <- BIC(fit)
      lrt  <- tryCatch(anova(M1, fit)$"Pr(>|Chi|)"[2], error = function(e) 1)
      if (!is.na(lrt) && lrt < 0.05) bic else Inf
    }, numeric(1))
    
    best_next <- names(which.min(candidate_bic))
    if (is.na(best_next) || candidate_bic[best_next] >= BIC_current) break
    
    selected    <- paste(selected, "+", best_next)
    BIC_current <- candidate_bic[best_next]
    remaining   <- setdiff(remaining, best_next)
    
    if (step == 2L) V_2nd[[length(V_2nd) + 1]] <- best_next
    if (step == 3L) V_3rd[[length(V_3rd) + 1]] <- best_next
    step <- step + 1L
  }
}

# Summarise selection frequencies across bootstrap replicates
freq_table <- full_join(
  as.data.frame(table(unlist(V_1st))) %>% rename(Variable = Var1, Step1 = Freq),
  as.data.frame(table(unlist(V_2nd))) %>% rename(Variable = Var1, Step2 = Freq),
  by = "Variable"
) %>%
  full_join(
    as.data.frame(table(unlist(V_3rd))) %>% rename(Variable = Var1, Step3 = Freq),
    by = "Variable"
  ) %>%
  replace(is.na(.), 0) %>%
  mutate(TotalFreq = Step1 + Step2 + Step3) %>%
  arrange(desc(TotalFreq))

print(head(freq_table, 10))


# =============================================================================
# 5.  FINAL MODEL: C-INDEX IN TRAINING AND TEST SETS
# =============================================================================

# Replace with the variables selected in your analysis
final_vars <- c("Predictor1", "Predictor2")   # e.g. selected from freq_table

final_formula <- as.formula(
  paste0("Surv(", endpoint_time, ", ", endpoint_status, ") ~ ",
         paste(final_vars, collapse = " + "))
)

# Helper: pool C-index across imputed datasets using Rubin's rules
pool_cindex <- function(c_vec, se_vec) {
  m     <- length(c_vec)
  est   <- mean(c_vec)
  vw    <- mean(se_vec^2)
  vb    <- var(c_vec)
  se    <- sqrt(vw + (1 + 1/m) * vb)
  c(C = est, SE = se,
    lower = est - qnorm(0.975) * se,
    upper = est + qnorm(0.975) * se)
}

# Training C-index
c_train <- numeric(n_imputations)
s_train <- numeric(n_imputations)

for (i in seq_len(n_imputations)) {
  fit        <- coxph(final_formula, data = imp_data_train[[i]])
  cstat      <- summary(fit)$concordance
  c_train[i] <- cstat[1]
  s_train[i] <- cstat[2]
}

ci_train <- pool_cindex(c_train, s_train)
cat(sprintf("Training C-index: %.2f (%.2f – %.2f)\n",
            ci_train["C"], ci_train["lower"], ci_train["upper"]))

# Test C-index (linear predictor from last training-set model transferred)
c_test <- numeric(n_imputations)
s_test <- numeric(n_imputations)

for (i in seq_len(n_imputations)) {
  fit_train  <- coxph(final_formula, data = imp_data_train[[i]])
  lp         <- predict(fit_train, newdata = imp_data_test[[i]], type = "lp")
  fit_test   <- coxph(
    as.formula(paste0("Surv(", endpoint_time, ", ", endpoint_status, ") ~ lp")),
    data = cbind(imp_data_test[[i]], lp = lp)
  )
  cstat      <- summary(fit_test)$concordance
  c_test[i]  <- cstat[1]
  s_test[i]  <- cstat[2]
}

ci_test <- pool_cindex(c_test, s_test)
cat(sprintf("Test C-index:     %.2f (%.2f – %.2f)\n",
            ci_test["C"], ci_test["lower"], ci_test["upper"]))


# =============================================================================
# 6.  CALIBRATION PLOT (test set, one imputed dataset)
# =============================================================================

# Use the first imputed test dataset for the calibration plot
cal_data <- imp_data_test[[1]]
cal_data[[endpoint_status]] <- as.integer(cal_data[[endpoint_status]])

# Fit final model on first imputed training set (with x = TRUE for predictRisk)
fit_cal <- coxph(final_formula, data = imp_data_train[[1]], x = TRUE)

# Predicted event probabilities at the chosen time horizon
pred_risk <- predictRisk(fit_cal,
                         newdata = cal_data,
                         times   = calibration_time)

# Hosmer-Lemeshow-style grouping (g groups)
g         <- 5
obs_event <- cal_data[[endpoint_status]]

cal_df <- data.frame(obs = obs_event, pred = as.numeric(pred_risk))
cal_df <- cal_df[order(cal_df$pred), ]
cal_df$group <- cut_number(cal_df$pred, g)

cal_summary <- cal_df %>%
  group_by(group) %>%
  summarise(
    mean_pred = mean(pred),
    mean_obs  = mean(obs),
    n         = n(),
    se_obs    = sd(obs) / sqrt(n()),
    .groups   = "drop"
  )

lm_cal <- lm(mean_obs ~ mean_pred, data = cal_summary)
cal_summary$lm_fit <- predict(lm_cal, newdata = cal_summary)

coefs <- coef(lm_cal)
ci    <- confint(lm_cal)
cat(sprintf("Calibration — Intercept: %.3f (%.3f, %.3f)\n",
            coefs[1], ci[1, 1], ci[1, 2]))
cat(sprintf("Calibration — Slope:     %.3f (%.3f, %.3f)\n",
            coefs[2], ci[2, 1], ci[2, 2]))

p_cal <- ggplot(cal_summary, aes(x = mean_pred, y = mean_obs)) +
  geom_abline(aes(intercept = 0, slope = 1, colour = "Ideal"),
              linewidth = 1) +
  geom_line(aes(y = lm_fit, colour = "Calibration fit"),
            linetype = 2, linewidth = 1) +
  geom_point(size = 4, colour = "blue") +
  geom_errorbar(aes(ymin = mean_obs - 1.96 * se_obs,
                    ymax = mean_obs + 1.96 * se_obs),
                width = 0.02, colour = "blue", linewidth = 1) +
  scale_colour_manual(values = c("Ideal" = "black",
                                 "Calibration fit" = "tomato")) +
  scale_x_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.2)) +
  scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.2)) +
  labs(x = "Predicted probability",
       y = "Observed proportion",
       title = paste("Calibration —", endpoint_time),
       colour = NULL) +
  theme_bw(base_size = 14) +
  theme(legend.position = c(0.25, 0.85))

print(p_cal)
ggsave(paste0("calibration_", endpoint_time, ".png"),
       plot = p_cal, width = 6, height = 6, dpi = 300)