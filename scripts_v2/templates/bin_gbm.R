library(gbm)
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
  objective_function <- function(eta, max_split_levels,
                                 min_node_size, bag_fraction) {

    # initialise variables here
    max_split_levels <- round(max_split_levels)
    min_node_size    <- round(min_node_size)

    result <- list()
    for (j in seq(INNER_FOLDS)) {
      x_train2 <- x_train[subfold_idx != j, ]
      y_train2 <- y_train[subfold_idx != j]
      x_val <- x_train[subfold_idx == j, ]
      y_val <- y_train[subfold_idx == j]
      start_time <- Sys.time()
      set.seed(SEED)
      model <- gbm(
        formula = y_train2 ~ .,
        data = cbind(x_train2, y_train2),
        distribution = "bernoulli",
        n.trees = ITERATIONS,
        interaction.depth = max_split_levels,
        shrinkage = eta,
        bag.fraction = bag_fraction,
        n.minobsinnode = min_node_size,
        verbose = FALSE
      )
      elapsed <- as.numeric(difftime(Sys.time(), start_time, units = "secs"))
      # type = "link" gives log-odds
      all_preds <- predict(model, x_val, type = "link", n.trees = 1:ITERATIONS)
      # calculate loss for each iteration
      log_odds <- apply(all_preds, 2, function(logOdds) loglik2(y_val, logOdds))
      result[[j]] <- list(
        model = model,
        log_odds = log_odds,
        fold = j,
        time = elapsed,
        iterations = NA,
        auc = NA
      )
    }
    # calculate best iteration using min log loss averaged across folds
    log_odds_mat <- sapply(result, function(res) res$log_odds)
    mean_log_odds <- apply(log_odds_mat, 1, mean)
    best_iter <- which.min(mean_log_odds)
    # update iterations and auc for each fold
    for (j in seq(INNER_FOLDS)) {
      # reinitialise x_val and y_val
      x_val <- x_train[subfold_idx == j, ]
      y_val <- y_train[subfold_idx == j]
      result[[j]]$iterations <- best_iter
      preds <- predict(result[[j]]$model, x_val, type = "response", n.trees = best_iter)
      result[[j]]$auc <- as.numeric(auc(y_val, preds, levels = c(0, 1), direction = "<"))
    }
    
    tmp_df <- data.frame(fold = sapply(result, function(res) res$fold),
                         round = round_i,
                         eta = eta,
                         max_split_levels = max_split_levels,
                         min_node_size = min_node_size,
                         bag_fraction = bag_fraction,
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
    bounds = GBM_PARAMS_BINARY_CLASSIFICATION,
    init_points = BO_INIT_POINTS,
    n_iter = BO_N_ITER
  )
  best_params <- bayes_opt$Best_Par
  history <- bayes_opt$History
  best_round <- bayes_opt$History[which.max(bayes_opt$History$Value), "Round"][[1]]
  best_iterations <- mean(fittings_df[fittings_df$round == best_round, "iterations"])

  # Retrain full model using best params (train2 + validation)
  final_model <- gbm(
    formula = y_train ~ .,
    data = cbind(x_train, y_train),
    distribution = "bernoulli",
    n.trees = ITERATIONS,
    interaction.depth = best_params["max_split_levels"],
    shrinkage = best_params["eta"],
    bag.fraction = best_params["bag_fraction"],
    n.minobsinnode = best_params["min_node_size"],
    verbose = FALSE
  )

  model_pred_func <- function(model, newdata, n_trees = NULL) {
    # outputmargin = FALSE to get probabilities
    if (is.null(n_trees)) predict(model, newdata, type = "response")
    else predict(model, newdata, type = "response", n.trees = n_trees)
  }
  save_metrics_classification(MODEL_OUTPUT_FOLDER, OUTPUT_FOLDER, ITERATIONS, prefix,
                              fold_k = k, final_model, model_pred_func, fittings_df,
                              best_params, history, best_iterations,
                              x_train, y_train, x_test, y_test,
                              threshold = 0.5)
}
