library(dplyr)
OUT_FOLDER = "C:/Users/jiaren/source/um_stats/test_run/output"

prefix <- "reg_student"
models <- c("guidegb", "gbm", "xgboost", "catboost")

dfs <- list()
for (model in models) {
    for (k in 1:5) {
        file_path <- file.path(OUT_FOLDER, prefix, paste0(model, "_fold_", k, "_best_params.csv"))
        if (file.exists(file_path)) {
            df_tmp <- read.csv(file_path, stringsAsFactors = FALSE, check.names = FALSE)
            df_tmp$model <- model
            df_tmp$fold <- k
            dfs[[length(dfs) + 1]] <- df_tmp
            message("Model: ", model, " Fold: ", k)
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
    select(-fold, -set, -eta, -max_split_levels, -min_node_size,
           -bag_fraction, -bagging_temperature, -iterations) %>%
    group_by(model) %>%
    summarize(across(everything(), list(mean = mean, se = ~ sd(.) / sqrt(length(.))), .names = "{.col}_{.fn}"),
              total_folds = n()) %>%
    ungroup()

# perform repeated measures ANOVA for accuracy, precision, recall, specificity, balanced_accuracy, auc, get p-values

summary(aov(mse ~ model + Error(fold/model), data = all_test_best))[[2]][[1]]$`Pr(>F)`[1]
summary(aov(rmse ~ model + Error(fold/model), data = all_test_best))[[2]][[1]]$`Pr(>F)`[1]
summary(aov(mae ~ model + Error(fold/model), data = all_test_best))[[2]][[1]]$`Pr(>F)`[1]

# output summary to csv
output_path <- file.path(OUT_FOLDER, paste0(prefix, "_summary_test_best.csv"))
write.csv(summary_test_best, output_path, row.names = FALSE)


all_train_best <- all_filter %>%
    filter(set == "train_best")
    
summary_train_best <- all_train_best %>%
    select(-fold, -set, -eta, -max_split_levels, -min_node_size,
           -bag_fraction, -bagging_temperature, -iterations) %>%
    group_by(model) %>%
    summarize(across(everything(), list(mean = mean, se = ~ sd(.) / sqrt(length(.))), .names = "{.col}_{.fn}"),
              total_folds = n()) %>%
    ungroup()

# output summary to csv
output_path <- file.path(OUT_FOLDER, paste0(prefix, "_summary_train_best.csv"))
write.csv(summary_train_best, output_path, row.names = FALSE)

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

all_best <- all_filter %>%
    filter(set %in% c("train_best", "test_best")) %>%
    group_by(model, fold) %>%
    summarize(
        mse_overfit  = diff_metric(mse, set),
        rmse_overfit = diff_metric(rmse, set),
        mae_overfit  = diff_metric(mae, set),
        .groups = "drop"
    )

# sense check mean, calculate SE for rmse_overfit
all_best %>%
    group_by(model) %>%
    summarize(
        mse_overfit_mean  = mean(mse_overfit, na.rm = TRUE),
        rmse_overfit_mean = mean(rmse_overfit, na.rm = TRUE),
        mae_overfit_mean  = mean(mae_overfit, na.rm = TRUE),
        rmse_overfit_se   = sd(rmse_overfit, na.rm = TRUE) / sqrt(sum(!is.na(rmse_overfit))),
        .groups = "drop"
    )

# perform anova on overfitting metrics
summary(aov(mse_overfit ~ model + Error(fold/model), data = all_best))[[2]][[1]]$`Pr(>F)`[1]
summary(aov(rmse_overfit ~ model + Error(fold/model), data = all_best))[[2]][[1]]$`Pr(>F)`[1]
summary(aov(mae_overfit ~ model + Error(fold/model), data = all_best))[[2]][[1]]$`Pr(>F)`[1]


# posthoc
library(emmeans)
m <- aov(rmse_overfit ~ model + Error(fold/model), data = all_best)
emm <- emmeans(m, ~ model)
pairs(emm, adjust = "tukey")

# perform tukey HSD



