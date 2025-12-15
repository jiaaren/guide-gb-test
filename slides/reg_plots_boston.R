root <- Sys.getenv("GUIDE_GB_ROOT", unset = "/Users/jkhong/Desktop/guide-gb-test")
for (f in list.files("R", full.names = TRUE)) source(f)

boston_rds <- readRDS("/Users/jkhong/Desktop/guide-gb-test/slides/reg_boston-guidegb_fold_1.rds")
data <- read.csv("/Users/jkhong/Desktop/guide-gb-test/data/reg_boston/boston_5fold.csv")
head(data)
x <- data[,1:13]
y <- data$y
# test idx
test_ids <- which(data$fold == 1)
test_x <- x[test_ids, ]
test_y <- y[test_ids]

preds <- predict(boston_rds, newdata = test_x, n_trees = 394)
rmse(test_y, preds)
# 1. plot residuals plot
# quartz()
# plot points as blue crosses
plot(preds, test_y - preds, main = "Boston", xlab = "Predictions", ylab = "Residuals", pch = 4, col = "blue")
# plot 95% CI lines
abline(h = c(-1.96, 1.96) * sd(test_y - preds), lty = 2, col = "red")
abline(h = 0, lty = 2)
# add legend
legend("topleft", legend = c("Observations", "95% Confidence Limits"), pch = c(4, NA), lty = c(NA, 2), col = c("blue", "red"))


# 2. Plot training and test error vs number of trees
train_errors <- sqrt(boston_rds$fit$err)
preds_mat <- predict(boston_rds, newdata = test_x, n_trees = 1:1000)
dim(preds_mat)
apply(preds_mat, 2, function(preds) rmse(test_y, preds)) -> test_errors

plot(1:1000, train_errors, type = "l", col = "blue", xlab = "Number of Trees", ylab = "RMSE",
        ylim = range(c(train_errors, test_errors)),
        main = "Boston")
lines(1:1000, test_errors, col = "red")
# early stop at 394 trees
abline(v = 394, lty = 2)
# add legend, which also include early stopping 
legend("topright", legend = c("Train RMSE", "Test RMSE", "Early Stopping"), col = c("blue", "red", "black"), lty = c(1, 1, 2))
