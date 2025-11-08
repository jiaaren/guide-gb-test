library(caret)
data <- read.csv('/Users/jkhong/Desktop/guide-gb-test/data/bin_churn/Customer Churn.csv')
# convert to simple data frame
data <- as.data.frame(data)
# convert column names to syntactically valid names
names(data) <- c("Call_Failure", "Complains", "Subscription_Length", "Charge_Amount", 
                 "Seconds_of_Use", "Frequency_of_use", "Frequency_of_SMS",
                 "Distinct_Called_Numbers", "Age_Group", "Tariff_Plan", "Status",
                 "Age", "Customer_Value", "Churn")

# rename Outcome column to y
names(data)[names(data) == "Churn"] <- "y"
# convert to factor for createFolds to stratify
data$y <- as.factor(data$y)

FOLDS <- 5
INNER_FOLDS <- 3
# outer folds (test indices)
set.seed(123)
folds_list <- createFolds(data$y, k = FOLDS, list = TRUE, returnTrain = FALSE)
data$fold <- NA_integer_
for (i in seq_along(folds_list)) data$fold[folds_list[[i]]] <- i

for (fold in seq_len(FOLDS)) {
  # get training data for this outer fold
  train_indices <- which(data$fold != fold)
  train_data <- data[train_indices, ]
  
  # inner folds (validation indices)
  inner_folds_list <- createFolds(train_data$y, k = INNER_FOLDS, list = TRUE, returnTrain = FALSE)
  for (i in seq_along(inner_folds_list)) {
    val_indices <- train_indices[inner_folds_list[[i]]]
    col_name <- paste0("fold_", fold)
    if (!col_name %in% names(data)) {
      data[[col_name]] <- NA_integer_
    }
    data[[col_name]][val_indices] <- i
  }
}

# verification of outer folds
table(data$fold)

# verification of inner folds
for (fold in seq_len(FOLDS)) {
  tab <- table(outer=data$fold, inner=data[[paste0("fold_", fold)]])
  print(tab)
}

# verify that splits are stratified
for (fold in seq_len(FOLDS)) {
  outer_tab <- table(data$y[data$fold == fold])
  print(paste("Outer Fold", fold))
  print(outer_tab / sum(outer_tab))
  
  for (inner_fold in seq_len(INNER_FOLDS)) {
    inner_tab <- table(data$y[data[[paste0("fold_", fold)]] == inner_fold & data$fold != fold])
    print(paste("  Inner Fold", inner_fold))
    print(inner_tab / sum(inner_tab))
  }
}

write.csv(data, file = "/Users/jkhong/Desktop/guide-gb-test/data/bin_churn/churn_5fold.csv", row.names = FALSE)

