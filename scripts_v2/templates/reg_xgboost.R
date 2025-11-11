library(xgboost)
library(rBayesianOptimization)

print(paste0("Running with iterations = ", ITERATIONS,
      ", BO_INIT_POINTS = ", BO_INIT_POINTS,
      ", BO_N_ITER = ", BO_N_ITER))

for (k in 1:FOLDS) {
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
        mse = mse(y_val, preds)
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
                         mse = sapply(result, function(res) res$mse),
                         iterations = sapply(result, function(res) res$iterations))
    fittings_df <<- rbind(fittings_df, tmp_df)
    round_i <<- round_i + 1
    mean_mse <- mean(sapply(result, function(res) res$mse))
    list(Score = -mean_mse)
  }

  set.seed(SEED)
  bayes_opt <- BayesianOptimization(
    FUN = objective_function,
    bounds = XGBOOST_PARAMS_REGRESSION,
    init_points = BO_INIT_POINTS,
    n_iter = BO_N_ITER
  )
  best_params <- bayes_opt$Best_Par
  history <- bayes_opt$History
  best_round <- bayes_opt$History[which.max(bayes_opt$History$Value), "Round"][[1]]
  best_iterations <- round(mean(fittings_df[fittings_df$round == best_round, "iterations"]))

  # Retrain full model using best params (train2 + validation)
  set.seed(SEED)
  final_model <- xgb.train(
    data = x_train,
    objective = "reg:squarederror",
    eta = best_params["eta"],
    max_depth = round(best_params["max_split_levels"]),
    min_child_weight = round(best_params["min_node_size"]),
    subsample = best_params["bag_fraction"],
    gamma = best_params["gamma"],
    lambda = best_params["lambda"],
    nrounds = ITERATIONS,
    verbose = 0
  )

  model_pred_func <- function(model, newdata, n_trees = NULL) {
    if (is.null(n_trees)) predict(model, newdata)
    else predict(model, newdata, iterationrange = c(1, n_trees))
  }

  save_metrics_regression(MODEL_OUTPUT_FOLDER, OUTPUT_FOLDER, ITERATIONS, prefix,
                         fold_k = k, final_model, model_pred_func, fittings_df,
                         best_params, history, best_iterations,
                          x_train, y_train, x_test, y_test)
}


# pred <- predict(final_model, x_test)
# plot(pred, y_test - pred,
#      xlab = "True Values",
#      ylab = "Residuals",
#      main = "GBM Regression Residuals")
# abline(h = 0, col = "red")
# # 95% CI
# ci <- 1.96 * sd(y_test - pred)
# abline(h = ci, col = "blue", lty = 2)
# abline(h = -ci, col = "blue", lty = 2)

