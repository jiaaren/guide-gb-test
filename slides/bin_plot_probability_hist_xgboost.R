library(pROC)
library(xgboost)

# load all files from this R folder
# src <- "C:/Users/jiaren/source/um_stats/test_run/guide-gb/R"
# for (f in list.files(src, pattern = "*.R")) {
#   source(file.path(src, f))
# }

root <- "C:/Users/jiaren/source/um_stats/test_run/bin_guidegb"
prefix <- "alz"
data <- read.csv(file.path(root, paste0(prefix, "_5fold.csv")))
x <- data[,-((ncol(data)-5):ncol(data))]
x$y <- NULL
x$Genotype <- as.factor(x$Genotype)
y <- data$y

k <- 1
xgb_model <- readRDS(file.path(root, paste0("bin_",prefix), paste0("xgboost_fold_", k, ".rds")))
fold_id <- paste0("fold_", k)
x_train <- x[data$fold != k, ]
y_train <- y[data$fold != k]
x_test <- x[data$fold == k, ]
y_test <- y[data$fold == k]


options(na.action = 'na.pass')
x_test_mat <- model.matrix(~ . -1, data = x_test)
options(na.action = 'na.omit')
dMatrix_test <- xgb.DMatrix(data = x_test_mat, label = y_test)

pred <- predict(xgb_model, dMatrix_test)
table(y_test, pred > 0.5)
hist(pred[y_test == 0], breaks = 10, col = rgb(0,0,1,0.5), xlim = c(0,1), main = "Predicted Probabilities", xlab = "Predicted Probability")
hist(pred[y_test == 1], breaks = 10, col = rgb(1,0,0,0.5), add = TRUE)
