library(pROC)

# load all files from this R folder
src <- "C:/Users/jiaren/source/um_stats/test_run/guide-gb/R"
for (f in list.files(src, pattern = "*.R")) {
  source(file.path(src, f))
}

root <- "C:/Users/jiaren/source/um_stats/test_run/bin_guidegb"
prefix <- "alz"
data <- read.csv(file.path(root, paste0(prefix, "_5fold.csv")))
x <- data[,-((ncol(data)-5):ncol(data))]
y <- data$y

k <- 1
ggb_model <- readRDS(file.path(root, paste0("bin_",prefix), paste0("guidegb_fold_", k, ".rds")))
fold_id <- paste0("fold_", k)
x_train <- x[data$fold != k, ]
y_train <- y[data$fold != k]
x_test <- x[data$fold == k, ]
y_test <- y[data$fold == k]

x11()
# Breastcancer
# pred <- predict(ggb_model, newdata = x_test, type = "response", n_trees = 118)
# hist(pred[y_test == 0], breaks = 10, col = rgb(0,0,1,0.5), xlim = c(0,1),
#     main = "Wisconsin Breast Cancer", xlab = "Predicted Probability")
# hist(pred[y_test == 1], breaks = 5, col = rgb(1,0,0,0.5), add = TRUE)
# legend("topright", legend = c("Benign", "Malignant"),
#        fill = c(rgb(0,0,1,0.5), rgb(1,0,0,0.5)))
# abline(v = 0.5, col = "darkgreen", lty = 2, lwd = 2)

# Alz
pred <- predict(ggb_model, newdata = x_test, type = "response", n_trees = 29)
hist(pred[y_test == 0], breaks = 10, col = rgb(0,0,1,0.5), xlim = c(0,1),
    main = "Alzheimers", xlab = "Predicted Probability")
hist(pred[y_test == 1], breaks = 10, col = rgb(1,0,0,0.5), add = TRUE)
legend("topright", legend = c("Control", "Impaired"),
       fill = c(rgb(0,0,1,0.5), rgb(1,0,0,0.5)))
abline(v = 0.5, col = "darkgreen", lty = 2, lwd = 2)


# Churn
# pred <- predict(ggb_model, newdata = x_test, type = "response", n_trees = 402)
# hist(pred[y_test == 0], breaks = 8, col = rgb(0,0,1,0.5), xlim = c(0,1),
#     main = "Iranian Churn", xlab = "Predicted Probability")
# hist(pred[y_test == 1], breaks = 8, col = rgb(1,0,0,0.5), add = TRUE)
# legend("topright", legend = c("No Churn", "Churn"),
#        fill = c(rgb(0,0,1,0.5), rgb(1,0,0,0.5)))
# abline(v = 0.5, col = "darkgreen", lty = 2, lwd = 2)

