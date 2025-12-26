# run analysis/utils/get_predictions.R first
path_pred <- "/home/jiaren/cv/prediction"

fold <- 1

# regression datasets
preds_ids <- c("reg_boston", "reg_friedman", "reg_student", "reg_avian", "reg_melbourne")
par(mfrow=c(3,2))
for (id in preds_ids) {
# id <- "reg_boston"
pred_fp <- file.path(path_pred, paste0(id, ".csv"))
pred_df <- read.csv(pred_fp)

fold_id <- paste0("fold_",fold)
fold_id
y <- pred_df$y
pred <- pred_df[[paste0(fold_id, "_pred")]]

test_y <- y[pred_df$fold == fold]
test_pred <- pred[pred_df$fold == fold]
test_resid <- test_y - test_pred
plot(test_pred, test_resid, main = id, xlab = "Predictions", ylab = "Residuals", pch = 4, col = "blue")
# make xlim and ylim even
# plot 95% CI lines
abline(h = c(-1.96, 1.96) * sd(test_resid), lty = 2, col = "red")
abline(h = 0, lty = 2)
# add legend
# legend("topleft", legend = c("Observations", "95% Confidence Limits"), pch = c(4, NA), lty = c(NA, 2), col = c("blue", "red"))
}

