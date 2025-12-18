library(dplyr)
OUT_FOLDER = "C:/Users/jiaren/source/um_stats/test_run/output"

prefix <- "bin_adult"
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
           accuracy, precision, recall, specificity, balanced_accuracy,
           auc, iterations)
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

summary(aov(accuracy ~ model + Error(fold/model), data = all_test_best))[[2]][[1]]$`Pr(>F)`[1]
summary(aov(precision ~ model + Error(fold/model), data = all_test_best))[[2]][[1]]$`Pr(>F)`[1]
summary(aov(recall ~ model + Error(fold/model), data = all_test_best))[[2]][[1]]$`Pr(>F)`[1]
summary(aov(specificity ~ model + Error(fold/model), data = all_test_best))[[2]][[1]]$`Pr(>F)`[1]
summary(aov(balanced_accuracy ~ model + Error(fold/model), data = all_test_best))[[2]][[1]]$`Pr(>F)`[1]
summary(aov(auc ~ model + Error(fold/model), data = all_test_best))[[2]][[1]]$`Pr(>F)`[1]


# output summary to csv
output_path <- file.path(OUT_FOLDER, paste0(prefix, "_summary_test_best.csv"))
write.csv(summary_test_best, output_path, row.names = FALSE)

# post hoc - AUC
library(emmeans)
emm <- emmeans(aov(balanced_accuracy ~ model + Error(fold/model), data = all_test_best), ~ model)
pairs(emm, adjust = "tukey")
