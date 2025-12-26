setwd("/Users/jkhong/Desktop/guide-gb-test")
path_output <- "analysis/evaluation/results"
path_pred <- "prediction"

mse <- function(actual, pred) {
  mean((actual - pred)^2)
}

ITERATIONS <- 1000
fold <- 1
fold_id <- paste0("fold_", fold)
subfolders <- c("reg_boston", "reg_friedman", "reg_student", "reg_concrete", "reg_avian","reg_melbourne")
par(mfrow=c(3,2))
for (subfolder in subfolders) {
id_trim <- gsub("reg_", "", subfolder)
# read best params metrics, to obtain best iterations
best_params <- file.path(path_output, subfolder, paste0("guidegb_",fold_id,"_best_params.csv"))
met <- read.csv(best_params)
best_it <- met[which(met$set == "test_best"), "iterations"]

pred_mat <- read.csv(file.path(path_pred, paste0(subfolder, "_", fold_id, ".csv")))
iteration_idx <- paste0("X",1:ITERATIONS)
train_y <- pred_mat$y[pred_mat$fold != fold]
train_preds <- pred_mat[pred_mat$fold != fold, iteration_idx]
train_err <- apply(train_preds, 2, function(z){mse(train_y, z)})
test_y <- pred_mat$y[pred_mat$fold == fold]
test_preds <- pred_mat[pred_mat$fold == fold, iteration_idx]
test_err <- apply(test_preds, 2, function(z){mse(test_y, z)})

# 2. Plot training and test error vs number of trees
plot(1:1000, train_err, type = "l", col = "blue", xlab = "Iterations", ylab = "RMSE",
    #  ylim = c(0.2, 0.4),
     main = id_trim)
lines(1:1000, test_err, col = "red")
# early stop at 394 trees
abline(v = best_it, lty = 2)
# add legend, which also include early stopping 
}
