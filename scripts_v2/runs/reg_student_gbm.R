NUM_CORES <- 3
FOLDS <- 5
INNER_FOLDS <- 3
EARLY_STOP_ROUNDS <- 50
SEED = 123

# root
root <- Sys.getenv("GUIDE_GB_ROOT", unset = "/Users/jkhong/Desktop/guide-gb-test")
prefix <- "gbm"
# load functions for GUIDE-GB
setwd(root)
# Load all functions into current session
for (f in list.files("R", full.names = TRUE)) source(f)
source("scripts_v2/runs/_const.R")
# update bag fraction to higher value due to small dataset size
GBM_PARAMS_REGRESSION$bag_fraction <- c(0.5, 1.0)

EPSILON <- 1e-5
# Bayesian Optimization params - uncomment to use own values instead of const.R
# ITERATIONS = 2
# BO_INIT_POINTS = 3
# BO_N_ITER = 2

data_indicator <- "reg_student"
data <- read.csv(file.path(root, "data", data_indicator, "student_5fold.csv"))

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

numerical_cols <- c("age", "traveltime", "studytime", "failures",
                    "famrel", "freetime", "goout", "Dalc",
                    "Walc", "health", "absences")
categorical_cols <- c("school", "sex", "address", "famsize", "Pstatus",
                      "Mjob", "Fjob", "reason", "guardian",
                      "schoolsup", "famsup", "paid", "activities",
                      "nursery", "higher", "internet", "romantic")
ordinal_cols <- c("Medu", "Fedu")
length(numerical_cols) + length(categorical_cols) + length(ordinal_cols)
# factorize categorical columns
for (col in categorical_cols) {
  x[[col]] <- as.factor(x[[col]])
}
# convert ordinal columns to numeric
for (col in ordinal_cols) {
  x[[col]] <- as.ordered(x[[col]])
}

# all features are numerical, hence no need need for encoding.

source("scripts_v2/templates/reg_gbm.R")
