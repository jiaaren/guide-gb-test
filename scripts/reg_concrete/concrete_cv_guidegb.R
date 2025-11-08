library(parallel)
library(rBayesianOptimization)

# check num cores
detectCores()

NUM_CORES <- 3
FOLDS <- 5
INNER_FOLDS <- 3
EARLY_STOP_ROUNDS <- 50
SEED = 123

ITERATIONS = 5
EPSILON <- 1e-5

# root
root <- Sys.getenv("GUIDE_GB_ROOT", unset = "/Users/jkhong/Desktop/guide-gb-test")
prefix <- 'guidegb'
# load functions for GUIDE-GB
setwd(root)
# Load all functions into current session
for (f in list.files("R", full.names = TRUE)) source(f)

data_indicator <- "reg_concrete"
data <- read.csv(file.path(root, "data", data_indicator, "concrete_5fold.csv"))

GUIDE_PATH = file.path(root, "guide_452_macos")
CONFIG_PATH = file.path(root, "data", data_indicator, "in")
GUIDE_RUN = file.path(root, "_guide_run")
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

# fold_col <- paste0("fold_", k)
# # create fold list for CV 1
# fold_list <- lapply(seq(INNER_FOLDS), function(j) {
#   list(
#     test_idx = which(data[fold_col] == j),
#     train_idx = which(!is.na(data[fold_col]) & data[fold_col] != j)
#   )
# })
# # count number of samples in each inner fold, does not equal to total
# sapply(fold_list, function(fold) { length(fold$test_idx) })
# sapply(fold_list, function(fold) { length(fold$train_idx) }) 
# nrow(x)

complexities <- c("constant_exhaustive", # "constant_quantiles",
                  "poly1", "poly2", "stepwise")

for (k in folds) {
  fold_col <- paste0("fold_", k)
  # folds test and train has been split in prior script
  x_test <- x[data$fold == k, ]
  y_test <- y[data$fold == k]
  x_train <- x[data$fold != k, ]
  y_train <- y[data$fold != k]
  subfold_idx <- data[[fold_col]][data$fold != k]

  fittings_df <- data.frame()
  round <- 1
  # X Fold inner CV Bayesian optimization on Train -> Validation
  objective_function <- function(eta, max_split_levels,
                                 min_node_size, bag_fraction,
                                 complexity) {
                                  # load functions for GUIDE-GB
    # initialise variables here
    max_split_levels <- round(max_split_levels)
    min_node_size    <- round(min_node_size)
    complexity <- complexities[round(complexity)]

    cl <- makeCluster(NUM_CORES)
    clusterExport(cl, varlist = c("x_train", "y_train", "subfold_idx",
                                  "GUIDE_PATH", "CONFIG_PATH", "SEED",
                                  "ITERATIONS", "EARLY_STOP_ROUNDS",
                                  "eta", "max_split_levels", "complexity",
                                  "min_node_size", "bag_fraction", "root"),
                                  envir = environment())

    result <- parLapply(cl, seq(INNER_FOLDS), function(j) {
    
      setwd(root)
      for (f in list.files("R", full.names = TRUE)) source(f)
      x_train2 <- x_train[subfold_idx != j, ]
      y_train2 <- y_train[subfold_idx != j]
      x_val <- x_train[subfold_idx == j, ]
      y_val <- y_train[subfold_idx == j]

      start_time <- Sys.time()
      model <- guide_gb(x_train2, y_train2, guide_path = GUIDE_PATH,
                        config_path = CONFIG_PATH, type = "regression",
                        complexity = complexity, eta = eta,
                        max_split_levels = max_split_levels,
                        min_node_size = min_node_size,
                        iterations = ITERATIONS, bag_fraction = bag_fraction, bag_seed = SEED,
                        val_x = x_val, val_y = y_val, early_stop_rounds = EARLY_STOP_ROUNDS)

      elapsed <- as.numeric(difftime(Sys.time(), start_time, units = "secs"))
      preds <- predict(model, x_val)
      # return fold, time, MSE and best iteration
      return(list(
        fold = j,
        time = elapsed,
        iterations = model$fit$iterations,
        mse = mean((y_val - preds)^2)
      ))
    })
    stopCluster(cl)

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
      eta = c(0.01, 1),
      max_split_levels = c(2L, 10L),
      min_node_size = c(2L, 25L),
      bag_fraction = c(0.5, 1.0),
      complexity = c(1L, 4L)
    ),
    init_points = 5,
    n_iter = 3
  )
  best_params <- bayes_opt$Best_Par
  best_round <- bayes_opt$History[which.max(bayes_opt$History$Value), "Round"][[1]]
  best_iterations <- mean(fittings_df[fittings_df$round == best_round, "iterations"])

  # Retrain full model using best params (train2 + validation)
  final_model <- guide_gb(x_train, y_train, guide_path = GUIDE_PATH,
                      config_path = CONFIG_PATH, type = "regression",
                      complexity = complexities[best_params["complexity"]],
                      eta = best_params["eta"],
                      max_split_levels = best_params["max_split_levels"],
                      min_node_size = best_params["min_node_size"],
                      bag_fraction = best_params["bag_fraction"],
                      bag_seed = SEED,
                      iterations = ITERATIONS)

  # calc test with all iterations
  test_preds <- predict(final_model, x_test)
  test_metric <- mse(y_test, test_preds)

  # calc test metric with best_iteration
  test_preds_best <- predict(final_model, x_test, n_trees=round(best_iterations))
  test_metric_best <- mse(y_test, test_preds_best)

  # save history, final model
  saveRDS(final_model, file.path(MODEL_OUTPUT_FOLDER, paste0(prefix, "_fold_", k, ".rds")))
  history <- bayes_opt$History
  write.csv(data.frame(history), file.path(OUTPUT_FOLDER, paste0(prefix, "_fold_", k, "_history.csv")), row.names = FALSE)
  write.csv(fittings_df, file.path(OUTPUT_FOLDER, paste0(prefix, "_fold_", k, "_fittings_history.csv")), row.names = FALSE)
  # save best params, along with train and test score
  best_params_df <- as.data.frame(t(best_params))
  best_params_df <- cbind(best_params_df,
                          it=ITERATIONS, train_mse = final_model$fit$err[ITERATIONS], test_mse=test_metric,
                          it_best=round(best_iterations), train_mse_best = final_model$fit$err[round(best_iterations)], test_mse_best=test_metric_best)
  write.csv(best_params_df, file.path(OUTPUT_FOLDER, paste0(prefix, "_fold_", k, "_best_params.csv")), row.names = FALSE)
}
