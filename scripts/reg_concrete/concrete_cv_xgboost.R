library(xgboost)
library(parallel)
library(rBayesianOptimization)

# check num cores
detectCores()

NUM_CORES <- 3
FOLDS <- 5
INNER_FOLDS <- 3
EARLY_STOP_ROUNDS <- 50
SEED = 123

ITERATIONS = 1000
EPSILON <- 1e-5

# root
root <- Sys.getenv("GUIDE_GB_ROOT", unset = "/Users/jkhong/Desktop/guide-gb-test")
prefix <- "xgboost"
# load functions for GUIDE-GB
setwd(root)
# Load all functions into current session
for (f in list.files("R", full.names = TRUE)) source(f)

data_indicator <- "reg_concrete"
data <- read.csv(file.path(root, "data", data_indicator, "concrete_5fold.csv"))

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
  subfold_idx <- data[[fold_col]][data$fold != k]

  fittings_df <- data.frame()
  round <- 1
  # X Fold inner CV Bayesian optimization on Train -> Validation
  objective_function <- function(eta, max_split_levels, min_node_size,
                                 bag_fraction, gamma, lambda) {
                                  # load functions for GUIDE-GB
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
        objective = "reg:squarederror",
        eta = eta,
        max_depth = max_split_levels,
        min_child_weight = min_node_size,
        subsample = bag_fraction,
        gamma = gamma,
        lambda = lambda,
        nrounds = ITERATIONS,
        watchlist = list(val = x_val),
        early_stopping_rounds = EARLY_STOP_ROUNDS,
        verbose = 0
      )
      elapsed <- as.numeric(difftime(Sys.time(), start_time, units = "secs"))
      preds <- predict(model, x_val)
      # return fold, time, MSE and best iteration
      result[[j]] <- list(
        fold = j,
        time = elapsed,
        iterations = model$best_iteration,
        mse = mean((y_val - preds)^2)
      )
    }
    tmp_df <- data.frame(fold = sapply(result, function(res) res$fold),
                         round = round,
                         eta = eta,
                         max_split_levels = max_split_levels,
                         min_node_size = min_node_size,
                         bag_fraction = bag_fraction,
                         time = sapply(result, function(res) res$time),
                         mse = sapply(result, function(res) res$mse),
                         iterations = sapply(result, function(res) res$iterations))
    fittings_df <<- rbind(fittings_df, tmp_df)
    round <<- round + 1
    mean_mse <- mean(sapply(result, function(res) res$mse))
    list(Score = -mean_mse)
  }

  set.seed(SEED)
  bayes_opt <- BayesianOptimization(
    FUN = objective_function,
    bounds = list(
      eta = c(0.01, 0.3),
      max_split_levels = c(3L, 10L),
      min_node_size = c(2L, 20L),
      bag_fraction = c(0.5, 1.0),
      gamma = c(0, 10),
      lambda = c(1e-3, 10)
    ),
    init_points = 5,
    n_iter = 20
  )
  best_params <- bayes_opt$Best_Par
  best_round <- bayes_opt$History[which.max(bayes_opt$History$Value), "Round"][[1]]
  best_iterations <- mean(fittings_df[fittings_df$round == best_round, "iterations"])

  # Retrain full model using best params (train2 + validation)
  set.seed(SEED)
  final_model <- xgb.train(
    data = x_train,
    objective = "reg:squarederror",
    eta = best_params["eta"],
    max_depth = round(best_params["max_split_levels"]),
    min_child_weight = round(best_params["min_node_size"]),
    gamma = best_params["gamma"],
    lambda = best_params["lambda"],
    subsample = best_params["bag_fraction"],
    nrounds = ITERATIONS,
    verbose = 0
  )

  # calc test with all iterations
  test_preds <- predict(final_model, x_test)
  test_metric <- mse(y_test, test_preds)
  train_metric <- mse(getinfo(x_train, "label"), predict(final_model, x_train))

  # calc test metric with best_iteration
  test_preds_best <- predict(final_model, x_test, iterationrange=c(1, round(best_iterations)))
  test_metric_best <- mse(y_test, test_preds_best)
  train_metric_best <- mse(getinfo(x_train, "label"), predict(final_model, x_train, iterationrange=c(1, round(best_iterations))))

  # save history, final model
  saveRDS(final_model, file.path(MODEL_OUTPUT_FOLDER, paste0(prefix, "_fold_", k, ".rds")))
  history <- bayes_opt$History
  write.csv(data.frame(history), file.path(OUTPUT_FOLDER, paste0(prefix, "_fold_", k, "_history.csv")), row.names = FALSE)
  write.csv(fittings_df, file.path(OUTPUT_FOLDER, paste0(prefix, "_fold_", k, "_fittings_history.csv")), row.names = FALSE)
  # save best params, along with train and test score
  best_params_df <- as.data.frame(t(best_params))
  best_params_df <- cbind(best_params_df,
                          it=ITERATIONS, train_mse=train_metric, test_mse=test_metric,
                          it_best=round(best_iterations), train_mse_best = train_metric_best, test_mse_best=test_metric_best)
  write.csv(best_params_df, file.path(OUTPUT_FOLDER, paste0(prefix, "_fold_", k, "_best_params.csv")), row.names = FALSE)
}
