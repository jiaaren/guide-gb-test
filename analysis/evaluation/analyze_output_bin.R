library(dplyr)
IN_FOLDER = "/Users/jkhong/Desktop/guide-gb-test/analysis/evaluation/results/"
OUT_FOLDER = "/Users/jkhong/Desktop/guide-gb-test/analysis/evaluation/results_summary/"

prefix <- "bin_alz"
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
           accuracy, precision, recall, specificity, balanced_accuracy,
           auc, iterations)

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

# Calculate p-values for classification metrics
p_accuracy <- summary(aov(accuracy ~ model + Error(fold/model), data = all_test_best))[[2]][[1]]$`Pr(>F)`[1]
p_precision <- summary(aov(precision ~ model + Error(fold/model), data = all_test_best))[[2]][[1]]$`Pr(>F)`[1]
p_recall <- summary(aov(recall ~ model + Error(fold/model), data = all_test_best))[[2]][[1]]$`Pr(>F)`[1]
p_specificity <- summary(aov(specificity ~ model + Error(fold/model), data = all_test_best))[[2]][[1]]$`Pr(>F)`[1]
p_balanced_accuracy <- summary(aov(balanced_accuracy ~ model + Error(fold/model), data = all_test_best))[[2]][[1]]$`Pr(>F)`[1]
p_auc <- summary(aov(auc ~ model + Error(fold/model), data = all_test_best))[[2]][[1]]$`Pr(>F)`[1]

# Create p-value row (ANOVA)
p_value_df <- data.frame(
    model = "p_value_anova",
    type = "p_value",
    accuracy_mean = p_accuracy,
    accuracy_se = NA,
    precision_mean = p_precision,
    precision_se = NA,
    recall_mean = p_recall,
    recall_se = NA,
    specificity_mean = p_specificity,
    specificity_se = NA,
    balanced_accuracy_mean = p_balanced_accuracy,
    balanced_accuracy_se = NA,
    auc_mean = p_auc,
    auc_se = NA,
    total_folds = NA
)

# Calculate p-values using Friedman test
p_accuracy_friedman <- friedman.test(accuracy ~ model | fold, data = all_test_best)$p.value
p_precision_friedman <- friedman.test(precision ~ model | fold, data = all_test_best)$p.value
p_recall_friedman <- friedman.test(recall ~ model | fold, data = all_test_best)$p.value
p_specificity_friedman <- friedman.test(specificity ~ model | fold, data = all_test_best)$p.value
p_balanced_accuracy_friedman <- friedman.test(balanced_accuracy ~ model | fold, data = all_test_best)$p.value
p_auc_friedman <- friedman.test(auc ~ model | fold, data = all_test_best)$p.value

# Create p-value row (Friedman)
p_value_friedman_df <- data.frame(
    model = "p_value_friedman",
    type = "p_value",
    accuracy_mean = p_accuracy_friedman,
    accuracy_se = NA,
    precision_mean = p_precision_friedman,
    precision_se = NA,
    recall_mean = p_recall_friedman,
    recall_se = NA,
    specificity_mean = p_specificity_friedman,
    specificity_se = NA,
    balanced_accuracy_mean = p_balanced_accuracy_friedman,
    balanced_accuracy_se = NA,
    auc_mean = p_auc_friedman,
    auc_se = NA,
    total_folds = NA
)

# Combine summary with p-values
final_summary <- bind_rows(summary_test_best, p_value_df, p_value_friedman_df)

# Output summary to csv
output_path <- file.path(OUT_FOLDER, paste0(prefix, "_summary_combined.csv"))
write.csv(final_summary, output_path, row.names = FALSE)

# # posthoc
# library(emmeans)
# m <- aov(balanced_accuracy ~ model + Error(fold/model), data = all_test_best)
# emm <- emmeans(m, ~ model)
# pairs(emm, adjust = "tukey")


library(PMCMRplus)
frdAllPairsNemenyiTest(accuracy ~ model | fold, data = all_test_best)
frdAllPairsNemenyiTest(recall ~ model | fold, data = all_test_best)
