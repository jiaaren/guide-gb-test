library(xgboost)
library(pROC)
library(rBayesianOptimization)

NUM_CORES <- 3
FOLDS <- 5
INNER_FOLDS <- 3
EARLY_STOP_ROUNDS <- 50
SEED = 123

ITERATIONS = 1000
EPSILON <- 1e-5

# Bayesian Optimization params
BO_INIT_POINTS = 5
BO_N_ITER = 20

# root
root <- Sys.getenv("GUIDE_GB_ROOT", unset = "/Users/jkhong/Desktop/guide-gb-test")
prefix <- 'xgboost'
# load functions for XGBoost
setwd(root)
# Load all functions into current session
for (f in list.files("R", full.names = TRUE)) source(f)

data_indicator <- "bin_churn"
data <- read.csv(file.path(root, "data", data_indicator, "churn_5fold.csv"))

OUTPUT_FOLDER = file.path(root, "output", data_indicator)
MODEL_OUTPUT_FOLDER = file.path(root, "models", data_indicator)

### EDIT END ###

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

dMatrix <- xgb.DMatrix(data = as.matrix(x), label = y)

for (k in folds) {
  fold_col <- paste0("fold_", k)
  # folds test and train has been split in prior script
  test_idx <- which(data$fold == k)
  train_idx <- which(data$fold != k)
  x_test <- slice(dMatrix, as.integer(test_idx))
  y_test <- getinfo(x_test, "label")
  x_train <- slice(dMatrix, as.integer(train_idx))
  y_train <- getinfo(x_train, "label")
  subfold_idx <- data[[fold_col]][data$fold != k]

  fittings_df <- data.frame()
  round_i <- 1
  # X Fold inner CV Bayesian optimization on Train -> Validation
  objective_function <- function(eta, max_split_levels, min_node_size,
                                 bag_fraction, gamma, lambda) {

    # initialise variables here
    max_split_levels <- round(max_split_levels)
    min_node_size    <- round(min_node_size)

    result <- list()
    for (j in seq(INNER_FOLDS)) {
      x_train2 <- slice(x_train, as.integer(which(subfold_idx != j)))
      x_val <- slice(x_train, as.integer(which(subfold_idx == j)))
      y_val <- getinfo(x_val, "label")
      start_time <- Sys.time()
      set.seed(SEED)
      model <- xgb.train(
        data = x_train2,
        objective = "binary:logistic",
        eta = eta,
        max_depth = max_split_levels,
        min_child_weight = min_node_size,
        subsample = bag_fraction,
        gamma = gamma,
        lambda = lambda,
        nrounds = ITERATIONS,
        watchlist = list(val = x_val),
        early_stopping_rounds = EARLY_STOP_ROUNDS,
        eval_metric = "logloss",
        verbose = 0
      )
      elapsed <- as.numeric(difftime(Sys.time(), start_time, units = "secs"))
      # outputmargin = FALSE to get probabilities
      preds <- predict(model, x_val, outputmargin = FALSE)
      # return fold, time, auc and best iteration
      result[[j]] <- list(
        fold = j,
        time = elapsed,
        iterations = model$best_iteration,
        auc = as.numeric(auc(y_val, preds, levels = c(0, 1), direction = "<"))
      )
    }
    tmp_df <- data.frame(fold = sapply(result, function(res) res$fold),
                         round = round_i,
                         eta = eta,
                         max_split_levels = max_split_levels,
                         min_node_size = min_node_size,
                         bag_fraction = bag_fraction,
                         gamma = gamma,
                         lambda = lambda,
                         time = sapply(result, function(res) res$time),
                         auc = sapply(result, function(res) res$auc),
                         iterations = sapply(result, function(res) res$iterations))
    fittings_df <<- rbind(fittings_df, tmp_df)
    round_i <<- round_i + 1
    mean_auc <- mean(sapply(result, function(res) res$auc))
    list(Score = mean_auc)
  }

  set.seed(SEED)
  bayes_opt <- BayesianOptimization(
    FUN = objective_function,
    bounds = XGBOOST_PARAMS_BINARY_CLASSIFICATION,
    init_points = BO_INIT_POINTS,
    n_iter = BO_N_ITER
  )
  best_params <- bayes_opt$Best_Par
  history <- bayes_opt$History
  best_round <- bayes_opt$History[which.max(bayes_opt$History$Value), "Round"][[1]]
  best_iterations <- mean(fittings_df[fittings_df$round == best_round, "iterations"])

  # Retrain full model using best params (train2 + validation)
  final_model <- xgb.train(
    data = x_train,
    objective = "binary:logistic",
    eta = best_params["eta"],
    max_depth = best_params["max_split_levels"],
    min_child_weight = best_params["min_node_size"],
    subsample = best_params["bag_fraction"],
    gamma = best_params["gamma"],
    lambda = best_params["lambda"],
    nrounds = ITERATIONS,
    eval_metric = "logloss",
    verbose = 0
  )

  model_pred_func <- function(model, newdata, n_trees = NULL) {
    # outputmargin = FALSE to get probabilities
    if (is.null(n_trees)) predict(model, newdata, outputmargin = FALSE)
    else predict(model, newdata, iterationrange = c(1, n_trees), outputmargin = FALSE)
  }
  save_metrics_classification(MODEL_OUTPUT_FOLDER, OUTPUT_FOLDER, ITERATIONS, prefix,
                              fold_k = k, final_model, model_pred_func, fittings_df,
                              best_params, history, best_iterations,
                              x_train, y_train, x_test, y_test,
                              threshold = 0.5)
}
