library(caret)
library(readxl)
data <- read_excel('/Users/jkhong/Desktop/guide-gb-test/data/reg_concrete/Concrete_Data.xls')
# convert to simple data frame
data <- as.data.frame(data)
# convert column names to syntactically valid names
names(data) <- c("Cement", "Blast_Furnace_Slag", "Fly_Ash", "Water", 
                 "Superplasticizer", "Coarse_Aggregate", "Fine_Aggregate", 
                 "Age", "Concrete_compressive_strength")

# rename Outcome column to y
names(data)[names(data) == "Concrete_compressive_strength"] <- "y"

FOLDS <- 5
INNER_FOLDS <- 3
# outer folds (test indices)
set.seed(123)
folds_list <- createFolds(1:nrow(data), k = FOLDS, list = TRUE, returnTrain = FALSE)
data$fold <- NA_integer_
for (i in seq_along(folds_list)) data$fold[folds_list[[i]]] <- i

for (fold in seq_len(FOLDS)) {
  # get training data for this outer fold
  train_indices <- which(data$fold != fold)
  train_data <- data[train_indices, ]
  
  # inner folds (validation indices)
  inner_folds_list <- createFolds(1:nrow(train_data), k = INNER_FOLDS, list = TRUE, returnTrain = FALSE)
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
data
write.csv(data, file = "/Users/jkhong/Desktop/guide-gb-test/data/reg_concrete/concrete_5fold.csv", row.names = FALSE)


create_dsc(data)
