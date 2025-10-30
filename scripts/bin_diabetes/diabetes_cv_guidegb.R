library(pROC)
library(caret)

# root
root <- Sys.getenv("GUIDE_GB_ROOT", unset = "/Users/jkhong/Desktop/guide-gb-test2")
prefix <- 'guidegb'
# load functions for GUIDE-GB
setwd(root)
# Load all functions into current session
for (f in list.files("R", full.names = TRUE)) source(f)
library(rBayesianOptimization)

GUIDE_PATH = file.path(root, "guide")
CONFIG_PATH = file.path(root, "data/bin_diabetes/in")
GUIDE_RUN = file.path(root, "_guide_run")
OUTPUT_FOLDER = file.path(root, "output/bin_diabetes")
MODEL_OUTPUT_FOLDER = file.path(root, "models/bin_diabetes")
ITERATIONS = 1000
EPSILON <- 1e-5

data <- read.csv(file.path(root, "data/bin_diabetes/diabetes_5fold.csv"))
y_idx <- which(colnames(data) == "y")
fold_idx <- which(colnames(data) == "fold")
x <- data[,-c(fold_idx, y_idx)]
y <- data$y
folds <- sort(unique(data$fold))

complexities <- c("constant_exhaustive", # "constant_quantiles",
                  "poly1", "poly2", "stepwise")

for (k in folds) {
  # folds test and train has been split in prior script
  x_test <- x[data$fold == k, ]
  y_test <- y[data$fold == k]
  x_train <- x[data$fold != k, ]
  y_train <- y[data$fold != k]

  # internally split train to train2 + validation with 80/20 split
  set.seed(456)
  #  perform stratified splitting, here groups 2 since binary classification
  val_idx <- createDataPartition(y_train, p = 0.2, list = FALSE)
  x_train2 <- x_train[-val_idx, ]
  y_train2 <- y_train[-val_idx]
  x_val <- x_train[val_idx, ]
  y_val <- y_train[val_idx]

  time_vec <- c()
  # Bayesian optimization on Train2 -> Validation
  objective_function <- function(eta, max_split_levels,
                                 min_node_size) {
    start_time <- Sys.time()

    max_split_levels <- round(max_split_levels)
    min_node_size    <- round(min_node_size)
    model <- guide_gb(x_train2, y_train2, guide_path = GUIDE_PATH,
                      config_path = CONFIG_PATH, type = "binary_classification",
                      complexity = "constant_exhaustive", eta = eta,
                      max_split_levels = max_split_levels,
                      min_node_size = min_node_size,
                      iterations = ITERATIONS, epsilon = EPSILON)
    elapsed <- as.numeric(difftime(Sys.time(), start_time, units = "secs"))
    time_vec <<- c(time_vec, elapsed)
    preds <- predict(model, x_val)
    auc_value <- as.numeric(auc(y_val, preds))
    # need negative since BayesianOptimization maximizes
    list(Score = auc_value)
  }

  set.seed(123)
  bayes_opt <- BayesianOptimization(
    FUN = objective_function,
    bounds = list(eta = c(0.01, 1),
                  max_split_levels = c(2L, 10L),
                  min_node_size = c(2L, 10L)),
                  init_points = 5,
                  n_iter = 20
    )

  best_params <- bayes_opt$Best_Par

  # Retrain full model using best params (train2 + validation)
  final_model <- guide_gb(x_train, y_train, guide_path = GUIDE_PATH,
                      config_path = CONFIG_PATH, type = "binary_classification",
                      complexity = "constant_exhaustive",
                      eta = best_params["eta"],
                      max_split_levels = best_params["max_split_levels"],
                      min_node_size = best_params["min_node_size"],
                      iterations = ITERATIONS, epsilon = EPSILON)
  test_preds <- predict(final_model, x_test)
  test_auc <- as.numeric(auc(y_test, test_preds))
  # obtain accuracy, recall, sensitivity 
  # and balanced accuracy ((recall + specificity) / 2)
  metrics <- calc_metrics(y_test, test_preds, threshold = 0.5)

  # save history, final model
  saveRDS(final_model, file.path(MODEL_OUTPUT_FOLDER, paste0(prefix, "_fold_", k, ".rds")))
  history <- bayes_opt$History
  history$Time <- time_vec
  write.csv(data.frame(history), file.path(OUTPUT_FOLDER, paste0(prefix, "_fold_", k, "_history.csv")), row.names = FALSE)
  # save best params, along with train and test score
  best_params_df <- as.data.frame(t(best_params))
  best_params_df <- cbind(best_params_df, auc=test_auc, t(metrics))
  write.csv(best_params_df, file.path(OUTPUT_FOLDER, paste0(prefix, "_fold_", k, "_best_params.csv")), row.names = FALSE)
}

