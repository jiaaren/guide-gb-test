library(catboost)
library(pROC)
library(rBayesianOptimization)

print(paste0("Running with iterations = ", ITERATIONS,
      ", BO_INIT_POINTS = ", BO_INIT_POINTS,
      ", BO_N_ITER = ", BO_N_ITER))

for (k in 1:FOLDS) {
  fold_col <- paste0("fold_", k)
  # folds test and train has been split in prior script
  x_test <- x[data$fold == k, ]
  y_test <- y[data$fold == k]
  x_train <- x[data$fold != k, ]
  y_train <- y[data$fold != k]
  subfold_idx <- data[[fold_col]][data$fold != k]

  fittings_df <- data.frame()
  round_i <- 1
  # X Fold inner CV Bayesian optimization on Train -> Validation
  objective_function <- function(eta, max_split_levels, min_node_size,
                                 bagging_temperature, rsm, l2_leaf_reg) {

    # initialise variables here
    max_split_levels <- round(max_split_levels)
    min_node_size    <- round(min_node_size)

    result <- list()
    for (j in seq(INNER_FOLDS)) {
      train2_pool <- catboost.load_pool(
        data = x_train[subfold_idx != j, ],
        label = y_train[subfold_idx != j]
      )
      val_pool <- catboost.load_pool(
        data = x_train[subfold_idx == j, ],
        label = y_train[subfold_idx == j]
      )
      y_val <- y_train[subfold_idx == j]
      start_time <- Sys.time()
      set.seed(SEED)
      model <- catboost.train(
        learn_pool = train2_pool,
        test_pool = val_pool,
        params = list(
          loss_function = "Logloss",
          eval_metric = "Logloss",
          learning_rate = eta,
          depth = max_split_levels,
          min_data_in_leaf = min_node_size,
          bagging_temperature = bagging_temperature,
          l2_leaf_reg = l2_leaf_reg,
          rsm = rsm,
          iterations = ITERATIONS,
          od_wait = EARLY_STOP_ROUNDS,
          random_seed = SEED
        )
      )
      elapsed <- as.numeric(difftime(Sys.time(), start_time, units = "secs"))
      # outputmargin = FALSE to get probabilities
      preds <- catboost.predict(model, val_pool, prediction_type = "Probability")
      # return fold, time, auc and best iteration
      result[[j]] <- list(
        fold = j,
        time = elapsed,
        iterations = model$tree_count,
        auc = as.numeric(auc(y_val, preds, levels = c(0, 1), direction = "<"))
      )
    }
    tmp_df <- data.frame(fold = sapply(result, function(res) res$fold),
                         round = round_i,
                         eta = eta,
                         max_split_levels = max_split_levels,
                         min_node_size = min_node_size,
                         bagging_temperature = bagging_temperature,
                         rsm = rsm,
                         l2_leaf_reg = l2_leaf_reg,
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
    bounds = CATBOOST_PARAMS_BINARY_CLASSIFICATION,
    init_points = BO_INIT_POINTS,
    n_iter = BO_N_ITER
  )
  best_params <- bayes_opt$Best_Par
  history <- bayes_opt$History
  best_round <- bayes_opt$History[which.max(bayes_opt$History$Value), "Round"][[1]]
  best_iterations <- mean(fittings_df[fittings_df$round == best_round, "iterations"])

  # Retrain full model using best params (train2 + validation)
  train_pool <- catboost.load_pool(data = x_train, label = y_train)
  test_pool  <- catboost.load_pool(data = x_test)
  final_model <- catboost.train(
    learn_pool = train_pool,
    params = list(
      loss_function = "Logloss",
      eval_metric = "Logloss",
      learning_rate = best_params["eta"],
      depth = best_params["max_split_levels"],
      min_data_in_leaf = best_params["min_node_size"],
      bagging_temperature = best_params["bagging_temperature"],
      l2_leaf_reg = best_params["l2_leaf_reg"],
      rsm = best_params["rsm"],
      iterations = ITERATIONS,
      od_wait = EARLY_STOP_ROUNDS,
      random_seed = SEED
    )
  )
  model_pred_func <- function(model, newdata, n_trees = NULL) {
    if (is.null(n_trees)) catboost.predict(model, newdata, prediction_type = "Probability")
    else catboost.predict(model, newdata, prediction_type = "Probability",
                          ntree_start = 0, ntree_end = n_trees)
  }
  save_metrics_classification(MODEL_OUTPUT_FOLDER, OUTPUT_FOLDER, ITERATIONS, prefix,
                              fold_k = k, final_model, model_pred_func, fittings_df,
                              best_params, history, best_iterations,
                              train_pool, y_train, test_pool, y_test,
                              threshold = 0.5)
}
