# load all files from this R folder
src <- "/Users/jkhong/Desktop/guide-gb-test/R"
for (f in list.files(src, pattern = "*.R")) {
  source(file.path(src, f))
}

rds_fp <- "/Users/jkhong/Desktop/guide-gb-test/analysis/features/reg_melbourne-guidegb_fold_1.rds"
model <- readRDS(rds_fp)
data_fp <- "/Users/jkhong/Desktop/guide-gb-test/data/reg_melbourne/melbourne_5fold.csv"
data <- read.csv(data_fp)
y <- data$y
x <- data[,1:(ncol(data) - 7)]

fold <- 1
x_test <- x[data$fold == fold, ]
y_test <- y[data$fold == fold]

pred <- predict(model, x_test)
res <- y_test - pred
plot(pred, y_test - pred)
hist(y_test - pred, breaks=40)
# 
shapiro.test(res)
qqnorm(res)
qqline(res, col = "red")


L <- function(y, pred) {
    mse(y, pred)
}

err_baseline <- L(y_test, pred)

# https://scikit-learn.org/stable/modules/permutation_importance.html


S <- 3
n <- nrow(x_test)
rand_seed <- 1
importance <- c()
for (col in colnames(x_test)) {
    total_importance_score = 0
    for (i in 1:S) {
        set.seed(rand_seed)
        rand_idx <- sample(1:n)
        rand_seed <- rand_seed + 1
        # create copy and shuffle in copy
        x_test_copy <- x_test
        x_test_copy[,col] <- x_test_copy[rand_idx,col]
        # calculate error on corrupted data
        y_pred_shuffle <- predict(model, x_test_copy)
        err_shuffle <- L(y_test, y_pred_shuffle)

        err_diff <- err_shuffle - err_baseline
        total_importance_score <- total_importance_score + err_diff
    }
    # average importance over S shuffles
    importance[col] <- total_importance_score / S
    print(paste("Processed for importance", col))
}

# Source: Molnar, C. (2022). Interpretable Machine Learning.
# You'll occasionally see negative values for permutation importances. In those cases,
# the predictions on the shuffled (or noisy) data happened to be more accurate than the real data.
# This happens when the feature didn't matter (should have had an importance close to 0),
# but random chance caused the predictions on shuffled data to be more accurate.
#
# negative importance are essentially noise

importance2 <- importance
importance2[importance2 < 0] <- 0
importance2 <- sort(importance2)
#           X1           X2           X3           X4           X5           X6
# 0.2657761550 0.2287686446 0.0811013766 0.3634723299 0.0601388395 0.0003502132
#           X7           X8           X9          X10
# 0.0003924413 0.0000000000 0.0000000000 0.0000000000
barplot(importance2 / sum(importance2), 
        main = "Permutation Feature Importance (Melbourne, GuideGB)",
        ylab = "Proportion of Importance",
        las = 2, cex.names = 0.7)

# Propertycount      Bedroom2        Suburb        Method       SellerG
#  0.0007339213  0.0057565939  0.0087792515  0.0094148896  0.0106282530
#           Car     YearBuilt      Bathroom    Regionname    Longtitude
#  0.0135099048  0.0174902619  0.0267764470  0.0295612913  0.0297962791
#   CouncilArea  BuildingArea     Lattitude         Rooms      Distance 
#  0.0307832895  0.0315890281  0.0389596675  0.0864943397  0.0920340822
#      Landsize      Postcode          Type
#  0.1120850123  0.1138792695  0.3417282176



# SHAP
options(download.file.method = "curl", download.file.extra = "-k -L")
install.packages(c("AppliedPredictiveModeling"))

