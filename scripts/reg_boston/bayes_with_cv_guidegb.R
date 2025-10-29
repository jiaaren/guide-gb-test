# root
root <- "/Users/jkhong/Desktop/guide-gb"

# load functions for GUIDE-GB
setwd(root)
# Load all functions into current session
for (f in list.files("R", full.names = TRUE)) source(f)
library(rBayesianOptimization)

GUIDE_PATH = file.path(root, "guide")
CONFIG_PATH = file.path(root, "data/reg_boston/in")
GUIDE_RUN = file.path(root, "_guide_run")
OUTPUT_FOLDER = file.path(root, "output/reg_boston/guidegb")
ITERATIONS = 500
EPSILON <- 1e-5

data <- read.csv(file.path(root, "data/reg_boston/boston_5fold.csv"))
y_idx <- which(colnames(data) == 'y')
fold_idx <- which(colnames(data) == 'fold')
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
  val_idx <- sample(1:nrow(x_train), 0.2 * nrow(x_train))
  x_train2 <- x_train[-val_idx, ]
  y_train2 <- y_train[-val_idx]
  x_val <- x_train[val_idx, ]
  y_val <- y_train[val_idx]

  time_vec <- c()
  # Bayesian optimization on Train2 -> Validation
  objective_function <- function(eta, max_split_levels,
                                 min_node_size, complexity) {
    start_time <- Sys.time()

    complexity <- complexities[round(complexity)]
    max_split_levels <- round(max_split_levels)
    min_node_size    <- round(min_node_size)
    model <- guide_gb(x_train2, y_train2, guide_path = GUIDE_PATH,
                      config_path = CONFIG_PATH, type = "regression",
                      complexity = complexity, eta = eta,
                      max_split_levels = max_split_levels,
                      min_node_size = min_node_size,
                      iterations = ITERATIONS, epsilon = EPSILON)
    elapsed <- as.numeric(difftime(Sys.time(), start_time, units = "secs"))
    time_vec <<- c(time_vec, elapsed)
    preds <- predict(model, x_val)
    score <- sqrt(mean((preds - y_val)^2))
    # need negative since BayesianOptimization maximizes
    list(Score = -score)
  }

  set.seed(123)
  bayes_opt <- BayesianOptimization(
    FUN = objective_function,
    bounds = list(eta = c(0.01, 1),
                  max_split_levels = c(2L, 10L),
                  min_node_size = c(2L, 10L),
                  complexity = c(1L, 4L)),
    init_points = 2,
    n_iter = 3
  )

  best_params <- bayes_opt$Best_Par
  data.frame(bayes_opt$History)

  # Retrain full model using best params (train2 + validation)
  final_model <- guide_gb(x_train, y_train, guide_path = GUIDE_PATH, run_folder = GUIDE_RUN,
                      config_path = CONFIG_PATH, type = "regression",
                      complexity = complexities[best_params['complexity']],
                      eta = best_params['eta'],
                      max_split_levels = best_params['max_split_levels'],
                      min_node_size = best_params['min_node_size'],
                      iterations = ITERATIONS, epsilon = EPSILON)
  test_preds <- predict(final_model, x_test)
  test_score <- sqrt(mean((test_preds - y_test)^2))
  train_score <- final_model$fit$err[final_model$fit$iterations]

  # save history, final model
  saveRDS(final_model, file.path(OUTPUT_FOLDER, paste0("guidegb_fold_", k, ".rds")))
  history <- bayes_opt$History
  history$Time <- time_vec
  write.csv(data.frame(history), file.path(OUTPUT_FOLDER, paste0("guidegb_fold_", k, "_history.csv")), row.names = FALSE)
  # save best params, along with train and test score
  best_params_df <- as.data.frame(t(best_params))
  best_params_df$complexity <- complexities[best_params_df$complexity]
  best_params_df$train_rmse <- train_score
  best_params_df$test_rmse <- test_score
  write.csv(best_params_df, file.path(OUTPUT_FOLDER, paste0("guidegb_fold_", k, "_best_params.csv")), row.names = FALSE)
  break
}

