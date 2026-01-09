library(gbm)

# permutation for xgboost
root <- "/Users/jkhong/Desktop/guide-gb-test"
setwd(root)

rds_folder <- "model-rds"
data_folder <- "data"
results_folder <- "analysis/evaluation/results"
model_id <- "gbm"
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

test_idx <- which(data$fold == k)
train_idx <- which(data$fold != k)
x_test <- x[test_idx, ]
y_test <- y[test_idx]

pred_baseline <- predict(model, x_test, n.trees = best_iteration)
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

    pred_shuffle <- predict(model, x_test_copy, n.trees = best_iteration)
    err_shuffle <- L(y_test, pred_shuffle)

    importances_arr[col] <- err_shuffle
}
importances_mat[k, ] <- importances_arr
print(paste("Completed fold", k))
}

colnames(importances_mat) <- c("baseline", colnames(x))
write.csv(importances_mat,
          file.path(root, results_folder, prefix,
                    paste0(model_id, "_permutation_importance_matrix.csv")),
          row.names = FALSE)


