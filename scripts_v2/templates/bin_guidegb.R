library(parallel)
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
  objective_function <- function(eta, max_split_levels,
                                 min_node_size, bag_fraction,
                                 complexity) {

    # initialise variables here
    max_split_levels <- round(max_split_levels)
    min_node_size    <- round(min_node_size)
    complexity <- COMPLEXITIES[round(complexity)]

    cl <- makeCluster(NUM_CORES)
    clusterExport(cl, varlist = c("x_train", "y_train", "subfold_idx",
                                  "GUIDE_PATH", "CONFIG_PATH", "SEED",
                                  "ITERATIONS", "EARLY_STOP_ROUNDS",
                                  "eta", "max_split_levels", "complexity",
                                  "min_node_size", "bag_fraction", "root"),
                  envir = environment())

    result <- parLapply(cl, seq(INNER_FOLDS), function(j) {
      # import for each worker
      setwd(root)
      library(pROC)
      for (f in list.files("R", full.names = TRUE)) source(f)
      x_train2 <- x_train[subfold_idx != j, ]
      y_train2 <- y_train[subfold_idx != j]
      x_val <- x_train[subfold_idx == j, ]
      y_val <- y_train[subfold_idx == j]

      start_time <- Sys.time()
      model <- guide_gb(x_train2, y_train2, guide_path = GUIDE_PATH,
                        config_path = CONFIG_PATH, type = "binary_classification",
                        complexity = complexity, eta = eta,
                        max_split_levels = max_split_levels,
                        min_node_size = min_node_size,
                        iterations = ITERATIONS, bag_fraction = bag_fraction, bag_seed = SEED,
                        val_x = x_val, val_y = y_val,
                        early_stop_rounds = EARLY_STOP_ROUNDS)

      elapsed <- as.numeric(difftime(Sys.time(), start_time, units = "secs"))
      preds <- predict(model, x_val, type = "response")
      auc_value <- as.numeric(auc(y_val, preds, levels = c(0, 1), direction = "<"))
      # return fold, time, auc and best iteration
      list(
        fold = j,
        time = elapsed,
        iterations = model$fit$iterations,
        auc = auc_value
      )
    })
    stopCluster(cl)

    tmp_df <- data.frame(fold = sapply(result, function(res) res$fold),
                         round = round_i,
                         eta = eta,
                         max_split_levels = max_split_levels,
                         min_node_size = min_node_size,
                         bag_fraction = bag_fraction,
                         complexity = complexity,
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
    bounds = GUIDE_GB_PARAMS_BINARY_CLASSIFICATION,
    init_points = BO_INIT_POINTS,
    n_iter = BO_N_ITER
  )
  best_params <- bayes_opt$Best_Par
  history <- bayes_opt$History
  best_round <- bayes_opt$History[which.max(bayes_opt$History$Value), "Round"][[1]]
  best_iterations <- mean(fittings_df[fittings_df$round == best_round, "iterations"])

  # Retrain full model using best params (train2 + validation)
  final_model <- guide_gb(x_train, y_train, guide_path = GUIDE_PATH,
                          config_path = CONFIG_PATH, type = "binary_classification",
                          complexity = COMPLEXITIES[best_params["complexity"]],
                          eta = best_params["eta"],
                          max_split_levels = best_params["max_split_levels"],
                          min_node_size = best_params["min_node_size"],
                          bag_fraction = best_params["bag_fraction"],
                          bag_seed = SEED,
                          iterations = ITERATIONS)

  model_pred_func <- function(model, newdata, n_trees = NULL) {
    if (is.null(n_trees)) predict(model, newdata, type = "response")
    else predict(model, newdata, type = "response", n_trees = n_trees)
  }
  save_metrics_classification(MODEL_OUTPUT_FOLDER, OUTPUT_FOLDER, ITERATIONS, prefix,
                              fold_k = k, final_model, model_pred_func, fittings_df,
                              best_params, history, best_iterations,
                              x_train, y_train, x_test, y_test,
                              threshold = 0.5)
}
