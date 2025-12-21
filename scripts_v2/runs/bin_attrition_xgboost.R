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

data_indicator <- "bin_attrition"
data <- read.csv(file.path(root, "data", data_indicator, "attrition_5fold.csv"))
  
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

# transform data (consistent with guide DSC)
numerical_vars <- c("Age", "DailyRate", "DistanceFromHome",
                    "HourlyRate", "MonthlyIncome", "MonthlyRate",
                    "NumCompaniesWorked", "PercentSalaryHike",
                    "TotalWorkingYears", "TrainingTimesLastYear",
                    "YearsAtCompany", "YearsInCurrentRole",
                    "YearsSinceLastPromotion", "YearsWithCurrManager")
ordinal_vars <- c("Education", "EnvironmentSatisfaction", "JobInvolvement",
                  "JobLevel", "JobSatisfaction", "PerformanceRating",
                  "RelationshipSatisfaction", "StockOptionLevel", "WorkLifeBalance")
categorical_vars <- c("BusinessTravel", "Department", "EducationField",
                      "Gender", "JobRole", "MaritalStatus", "OverTime")
for (c in numerical_vars) {
  x[[c]] <- as.numeric(x[[c]])
}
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
