# run analysis/utils/get_predictions.R first
path_pred <- "/home/jiaren/cv/prediction"

fold <- 1
breaks = 10

# regression datasets
preds_ids <- c("bin_bcancer", "bin_churn", "bin_alz", "bin_credit", "bin_attrition", "bin_bankrupt")

par(mfrow=c(3,2))
for (id in preds_ids) {
pred_fp <- file.path(path_pred, paste0(id, ".csv"))
pred_df <- read.csv(pred_fp)

fold_id <- paste0("fold_",fold)
fold_id
y <- pred_df$y
a <- pred_df[[paste0(fold_id, "_pred")]]
pred <- 1/(1+exp(-a))

test_y <- y[pred_df$fold == fold]
test_pred <- pred[pred_df$fold == fold]

brks <- seq(0, 1, length.out = breaks + 1)
h0 <- hist(test_pred[test_y == 0], breaks = brks, plot = FALSE)
h1 <- hist(test_pred[test_y == 1], breaks = brks, plot = FALSE)
ymax <- max(h0$counts, h1$counts)   

hist(test_pred[test_y == 0], breaks = brks,
     col = rgb(0, 0, 1, 0.5), xlim = c(0, 1), ylim = c(0, ymax),
     main = id, xlab = "Predicted Probability")
hist(test_pred[test_y == 1], breaks = brks,
     col = rgb(1, 0, 0, 0.5), add = TRUE)
legend("topright", legend = c("True negative class", "True positive class"),
       fill = c(rgb(0,0,1,0.5), rgb(1,0,0,0.5)))
abline(v = 0.5, col = "darkgreen", lty = 2, lwd = 2)
}



