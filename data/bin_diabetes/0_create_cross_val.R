library(caret)
data <- read.csv('C:\\Users\\jiaren\\source\\guide-gb-test\\data\\class_diabetes\\diabetes.csv')

# rename Outcome column to y
names(data)[names(data) == "Outcome"] <- "y"

# stratify splitting
set.seed(123)
folds_list <- createFolds(data$y, k = 5, list = TRUE, returnTrain = FALSE)
data$fold <- NA_integer_
for (i in seq_along(folds_list)) data$fold[folds_list[[i]]] <- i

# tabulate counts for fold
table(data$fold)
write.csv(data, file = "C:\\Users\\jiaren\\source\\guide-gb-test\\data\\class_diabetes\\in\\diabetes.csv", row.names = FALSE)

