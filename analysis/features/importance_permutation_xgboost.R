library(xgboost)

# permutation for xgboost
root <- "/Users/jkhong/Desktop/guide-gb-test"
setwd(root)

rds_folder <- "model-rds"
data_folder <- "data"
results_folder <- "analysis/evaluation/results"
model_id <- "xgboost"
prefix <- "reg_melbourne"
trim_prefix <- gsub("reg_", "", prefix)
data <- read.csv(file.path(root, data_folder, prefix, paste0(trim_prefix, "_5fold.csv")))
x <- data[, 1:(ncol(data) - 7)]
y <- data$y


# fold
# k <- 1
importances_mat <- matrix(0, nrow=5, ncol=ncol(x)+1)
for (k in 1:5) {
# importances
importances_arr <- c()
# get model
rds_path <- file.path(root, rds_folder, prefix, paste0(model_id, "_fold_", k, ".rds"))
model <- readRDS(rds_path)
# get best params
results_path <- file.path(root, results_folder, prefix, paste0(model_id, "_fold_", k, "_best_params.csv"))
results <- read.csv(results_path)
best_iteration <- results$iterations[which(results$set == "test_best")]

L <- function(y, pred) {
    sqrt(mean((y - pred)^2))
}

categorical_cols <- c(
  "Suburb", "Type", "Method", "SellerG",
  "Postcode", "CouncilArea", "Regionname"
)
# factorize categorical columns
for (col in categorical_cols) {
  x[[col]] <- as.factor(x[[col]])
}

# process data for xgboost
options(na.action = "na.pass")
x_mat <- model.matrix(~ . - 1, data = x)
options(na.action = "na.omit")
dMatrix <- xgb.DMatrix(data = x_mat, label = y)

test_idx <- which(data$fold == k)
train_idx <- which(data$fold != k)
x_test <- slice(dMatrix, as.integer(test_idx))
y_test <- getinfo(x_test, "label")

pred_baseline <- predict(model, x_test, iterationrange = c(1, best_iteration))
err_baseline <- L(y_test, pred_baseline)
importances_arr["baseline"] <- err_baseline

raw_x_test <- x[test_idx, ]
raw_x_train <- x[train_idx, ]
rand_id <- 1
for (col in colnames(x)) {
    # shuffle based on col
    set.seed(rand_id)
    rand_id <- rand_id + 1
    rand_idx <- sample(1:nrow(raw_x_test))
    x_test_copy <- raw_x_test
    x_test_copy[,col] <- x_test_copy[rand_idx,col]

    # temporarily combine with training data to ensure all levels are present
    x_combined <- rbind(raw_x_train, x_test_copy)

    # one-hot encode
    options(na.action = "na.pass")
    x_test_copy_mat <- model.matrix(~ . - 1, data = x_combined)
    options(na.action = "na.omit")

    # extract test rows (skip training)
    n_train <- nrow(raw_x_train)
    x_test_copy_mat <- x_test_copy_mat[(n_train + 1):nrow(x_test_copy_mat), ]

    # Predict
    dMatrix_shuffled <- xgb.DMatrix(data = x_test_copy_mat, label = y_test)
    pred_shuffle <- predict(model, dMatrix_shuffled, iterationrange = c(1, best_iteration))
    err_shuffle <- L(y_test, pred_shuffle)

    importances_arr[col] <- err_shuffle
}
importances_mat[k, ] <- importances_arr
print(paste("Completed fold", k))
}

colnames(importances_mat) <- c("baseline", colnames(x))
importance <- colMeans(importances_mat)
# Source: Molnar, C. (2022). Interpretable Machine Learning.
# You'll occasionally see negative values for permutation importances. In those cases,
# the predictions on the shuffled (or noisy) data happened to be more accurate than the real data.
# This happens when the feature didn't matter (should have had an importance close to 0),
# but random chance caused the predictions on shuffled data to be more accurate.
# negative importance are essentially noise
importance
# plot importance
importance2 <- importance
importance2[importance2 < 0] <- 0
importance2 <- sort(importance2)
barplot(importance2, las=2, cex.names=0.7, main="Permutation Feature Importance (XGBoost)")

# plot importance with boxplot
importance_df <- as.data.frame(importances_mat)
colnames(importance_df) <- colnames(x)
importance_melted <- reshape2::melt(importance_df)
# sort by mean importance
importance_means <- colMeans(importance_df)
importance_melted$variable <- factor(importance_melted$variable,
                                      levels = names(sort(importance_means)))
# boxplot
library(ggplot2)
ggplot(importance_melted, aes(x=variable, y=value)) +
    geom_boxplot() +
    labs(title="Permutation Feature Importance (XGBoost)",
         x="Feature",
         y="Importance (Increase in RMSE)") +
    theme_minimal()

write.csv(importances_mat,
          file.path(root, results_folder, prefix,
                    paste0(model_id, "_permutation_importance_matrix.csv")),
          row.names = FALSE)

