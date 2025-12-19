library(dplyr)
IN_FOLDER = "/Users/jkhong/Desktop/guide-gb-test/analysis/evaluation/results/"
OUT_FOLDER = "/Users/jkhong/Desktop/guide-gb-test/analysis/evaluation/results_summary/"

prefix <- "reg_melbourne"
models <- c("guidegb", "gbm", "xgboost", "catboost")

dfs <- list()
for (model in models) {
    for (k in 1:5) {
        file_path <- file.path(IN_FOLDER, prefix, paste0(model, "_fold_", k, "_best_params.csv"))
        if (file.exists(file_path)) {
            df_tmp <- read.csv(file_path, stringsAsFactors = FALSE, check.names = FALSE)
            df_tmp$model <- model
            df_tmp$fold <- k
            dfs[[length(dfs) + 1]] <- df_tmp
        } else {
            message("File does not exist: ", file_path)
        }
    }
}

all <- bind_rows(dfs)
all$fold <- as.factor(all$fold)
all$model <- as.factor(all$model)
all_filter <- all %>%
    select(set, model, fold, eta, max_split_levels,
           min_node_size, bag_fraction, bagging_temperature,
           mse, rmse, mae, iterations)
# group by set and model to get average metrics, SE of metrics, total folds
all_test_best <- all_filter %>%
    filter(set == "test_best")

summary_test_best <- all_test_best %>%
    mutate(type = "test") %>%
    select(-fold, -set, -eta, -max_split_levels, -min_node_size,
           -bag_fraction, -bagging_temperature, -iterations) %>%
    group_by(model, type) %>%
    summarize(across(everything(), list(mean = mean, se = ~ sd(.) / sqrt(length(.))), .names = "{.col}_{.fn}"),
              total_folds = n()) %>%
    ungroup()

all_train_best <- all_filter %>%
    filter(set == "train_best")
    
summary_train_best <- all_train_best %>%
    mutate(type = "train") %>%
    select(-fold, -set, -eta, -max_split_levels, -min_node_size,
           -bag_fraction, -bagging_temperature, -iterations) %>%
    group_by(model, type) %>%
    summarize(across(everything(), list(mean = mean, se = ~ sd(.) / sqrt(length(.))), .names = "{.col}_{.fn}"),
              total_folds = n()) %>%
    ungroup()

# calculate overfitting as the difference between train and test metrics for each fold
# without pivot_wider
diff_metric <- function(metric_vec, set_vec) {
    if (any(set_vec == "train_best") && any(set_vec == "test_best")) {
        train_val <- metric_vec[which(set_vec == "train_best")[1]]
        test_val  <- metric_vec[which(set_vec == "test_best")[1]]
        return(train_val - test_val)
    }
    NA_real_
}

all_diff <- all_filter %>%
    filter(set %in% c("train_best", "test_best")) %>%
    group_by(model, fold) %>%
    summarize(
        mse  = diff_metric(mse, set),
        rmse = diff_metric(rmse, set),
        mae  = diff_metric(mae, set),
        .groups = "drop"
    )

summary_overfit <- all_diff %>%
    mutate(type = "overfit") %>%
    select(-fold) %>%
    group_by(model, type) %>%
    summarize(across(everything(), list(mean = mean, se = ~ sd(.) / sqrt(length(.))), .names = "{.col}_{.fn}"),
              total_folds = n()) %>%
    ungroup()


combined_summary <- bind_rows(
    summary_test_best,
    summary_train_best,
    summary_overfit
)

# Calculate p-values
p_mse_test <- summary(aov(mse ~ model + Error(fold/model), data = all_test_best))[[2]][[1]]$`Pr(>F)`[1]
p_rmse_test <- summary(aov(rmse ~ model + Error(fold/model), data = all_test_best))[[2]][[1]]$`Pr(>F)`[1]
p_mae_test <- summary(aov(mae ~ model + Error(fold/model), data = all_test_best))[[2]][[1]]$`Pr(>F)`[1]

p_mse_overfit <- summary(aov(mse ~ model + Error(fold/model), data = all_diff))[[2]][[1]]$`Pr(>F)`[1]
p_rmse_overfit <- summary(aov(rmse ~ model + Error(fold/model), data = all_diff))[[2]][[1]]$`Pr(>F)`[1]
p_mae_overfit <- summary(aov(mae ~ model + Error(fold/model), data = all_diff))[[2]][[1]]$`Pr(>F)`[1]

# Create p-value rows
p_value_df <- data.frame(
    model = c("p_value_test", "p_value_overfit"),
    type = c("p_value", "p_value"),
    mse_mean = c(p_mse_test, p_mse_overfit),
    mse_se = c(NA, NA),
    rmse_mean = c(p_rmse_test, p_rmse_overfit),
    rmse_se = c(NA, NA),
    mae_mean = c(p_mae_test, p_mae_overfit),
    mae_se = c(NA, NA),
    total_folds = c(NA, NA)
)

# Handle overfit column names if present
if ("mse_overfit_mean" %in% names(combined_summary)) {
    p_value_df$mse_overfit_mean <- c(NA, p_mse_overfit)
    p_value_df$mse_overfit_se <- c(NA, NA)
    p_value_df$rmse_overfit_mean <- c(NA, p_rmse_overfit)
    p_value_df$rmse_overfit_se <- c(NA, NA)
    p_value_df$mae_overfit_mean <- c(NA, p_mae_overfit)
    p_value_df$mae_overfit_se <- c(NA, NA)
}

final_summary <- bind_rows(combined_summary, p_value_df)
output_path <- file.path(OUT_FOLDER, paste0(prefix, "_summary_combined.csv"))
write.csv(final_summary, output_path, row.names = FALSE)

# # posthoc
# library(emmeans)
# m <- aov(rmse ~ model + Error(fold/model), data = all_diff)
# emm <- emmeans(m, ~ model)
# pairs(emm, adjust = "tukey")

# # perform tukey HSD
# output_path <- file.path(OUT_FOLDER, paste0(prefix, "_summary_combined.csv"))
# write.csv(final_summary, output_path, row.names = FALSE)

