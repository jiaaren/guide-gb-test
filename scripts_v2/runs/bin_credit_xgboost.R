library(xgboost)

NUM_CORES <- 3
FOLDS <- 5
INNER_FOLDS <- 3
EARLY_STOP_ROUNDS <- 50
SEED = 123

# root
root <- Sys.getenv("GUIDE_GB_ROOT", unset = "/Users/jkhong/Desktop/guide-gb-test")
prefix <- 'xgboost'
# load functions for XGBoost
setwd(root)
# Load all functions into current session
for (f in list.files("R", full.names = TRUE)) source(f)
source("scripts_v2/runs/_const.R")

EPSILON <- 1e-5
# Bayesian Optimization params - uncomment to use own values instead of const.R
# ITERATIONS = 1
# BO_INIT_POINTS = 3
# BO_N_ITER = 2

data_indicator <- "bin_credit"
data <- read.csv(file.path(root, "data", data_indicator, "credit_5fold.csv"))

OUTPUT_FOLDER = file.path(root, "output", data_indicator)
MODEL_OUTPUT_FOLDER = file.path(root, "models", data_indicator)

# check existence of output folders
if (!dir.exists(OUTPUT_FOLDER)) {
  dir.create(OUTPUT_FOLDER, recursive = TRUE)
}
if (!dir.exists(MODEL_OUTPUT_FOLDER)) {
  dir.create(MODEL_OUTPUT_FOLDER, recursive = TRUE)
}

folds <- sort(unique(data$fold))

y_idx <- which(colnames(data) == "y")
fold_idx <- which(colnames(data) == "fold")
sub_folds_cols <- sapply(folds, function(i) paste0("fold_", i))
sub_fold_idx <- which(colnames(data) %in% sub_folds_cols)
x <- data[,-c(fold_idx, y_idx, sub_fold_idx)]
y <- data$y
colnames(x)

numerical_vars <- c("A2", "A3", "A8", "A11", "A14", "A15")
ordinal_vars <- c()
categorical_vars <- c("A1", "A4", "A5", "A6", "A7", "A9", "A10", "A12", "A13")
for (c in categorical_vars) {
  x[[c]] <- as.factor(x[[c]])
}
for (c in ordinal_vars) {
  x[[c]] <- as.ordered(x[[c]])
}
options(na.action = "na.pass")
x_mat <- model.matrix(~ . - 1, data = x)
options(na.action = "na.omit")
dMatrix <- xgb.DMatrix(data = x_mat, label = y)

source("scripts_v2/templates/bin_xgboost.R")
