library(caret)
data <- read.csv('/Users/jkhong/Desktop/guide-gb-test2/data/bin_churn/Customer Churn.csv')

# rename Outcome column to y
names(data)[names(data) == "Churn"] <- "y"
# skewed dataset
table(data$y)

# stratify splitting
set.seed(123)
folds_list <- createFolds(data$y, k = 5, list = TRUE, returnTrain = FALSE)
data$fold <- NA_integer_
for (i in seq_along(folds_list)) data$fold[folds_list[[i]]] <- i

# tabulate counts for fold
table(data$fold)
write.csv(data, file = "/Users/jkhong/Desktop/guide-gb-test2/data/bin_churn/churn_5fold.csv", row.names = FALSE)
