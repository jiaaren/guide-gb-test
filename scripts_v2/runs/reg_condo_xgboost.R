library(xgboost)

NUM_CORES <- 3
FOLDS <- 5
INNER_FOLDS <- 3
EARLY_STOP_ROUNDS <- 50
SEED = 123

# root
root <- Sys.getenv("GUIDE_GB_ROOT", unset = "/Users/jkhong/Desktop/guide-gb-test")
prefix <- "xgboost"
# load functions for GUIDE-GB
setwd(root)
# Load all functions into current session
for (f in list.files("R", full.names = TRUE)) source(f)
source("scripts_v2/runs/_const.R")

EPSILON <- 1e-5
# Bayesian Optimization params - uncomment to use own values instead of const.R
# ITERATIONS = 1000
# BO_INIT_POINTS = 3
# BO_N_ITER = 2

data_indicator <- "reg_condo"
data <- read.csv(file.path(root, "data", data_indicator, "condo_5fold.csv"))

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

numerical_cols <- c("Total.Units", "Property.Size")
categorical_cols <- c(
  "Developer", "Tenure.Type", "Property.Type", "Floor.Range",
  "Land.Title", "School_indicator", "Park_indicator", "Hospital_indicator",
  "Railway.Station_indicator", "Bus.Stop_indicator", "Mall_indicator",
  "Highway_indicator", "Facility_Gymnasium", "Facility_Playground",
  "Facility_Parking", "Facility_Swimming.Pool", "Facility_Minimart",
  "Facility_Security", "Facility_Lift", "Facility_Multipurpose.hall",
  "Facility_Barbeque.area", "Facility_Tennis.Court", "Facility_Squash.Court",
  "Facility_Sauna", "Facility_Jogging.Track", "Facility_Club.house",
  "Year_Category_Num", "State", "City"
)
ordinal_cols <- c("X..of.Floors", "Bedroom", "Bathroom", "Parking.Lot")
length(numerical_cols) + length(categorical_cols) + length(ordinal_cols)
# factorize categorical columns
for (col in categorical_cols) {
  x[[col]] <- as.factor(x[[col]])
}
# convert ordinal columns to numeric
for (col in ordinal_cols) {
  x[[col]] <- as.ordered(x[[col]])
}

# don't remove NA for xgboost
options(na.action = "na.pass")
x_mat <- model.matrix(~ . - 1, data = x)
options(na.action = "na.omit")
dMatrix <- xgb.DMatrix(data = x_mat, label = y)

source("scripts_v2/templates/reg_xgboost.R")
