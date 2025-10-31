library(xgboost)

# root
root <- Sys.getenv("GUIDE_GB_ROOT", unset = "/Users/jkhong/Desktop/guide-gb-test2")
prefix <- 'xgboost'
# load functions for GUIDE-GB
setwd(root)
# Load all functions into current session
for (f in list.files("R", full.names = TRUE)) source(f)
library(rBayesianOptimization)

GUIDE_PATH = file.path(root, "guide")
CONFIG_PATH = file.path(root, "data/reg_condo/in")
GUIDE_RUN = file.path(root, "_guide_run")
OUTPUT_FOLDER = file.path(root, "output/reg_condo")
MODEL_OUTPUT_FOLDER = file.path(root, "models/reg_condo")
ITERATIONS = 500
EPSILON <- 1e-5

data <- read.csv(file.path(root, "data/reg_condo/condo_clean.csv"))
y_idx <- which(colnames(data) == 'y')
fold_idx <- which(colnames(data) == 'fold')
x <- data[,-c(fold_idx, y_idx)]
y <- data$y
folds <- sort(unique(data$fold))

complexities <- c("constant_exhaustive", # "constant_quantiles",
                  "poly1", "poly2", "stepwise")

## Processing for xgboost
cat_cols <- names(Filter(is.character, x))
num_cols <- setdiff(names(x), cat_cols)
x[cat_cols] <- lapply(x[cat_cols], factor)
# for (col in cat_cols) {
#   x[[col]] <- as.integer(factor(x[[col]])) - 1
# }

## End processing for xgboost

for (k in folds) {
  # folds test and train has been split in prior script
  x_test <- x[data$fold == k, ]
  y_test <- y[data$fold == k]
  x_train <- x[data$fold != k, ]
  y_train <- y[data$fold != k]

  options(na.action='na.pass')
  x_trainb <- model.matrix(~ . -1, data = x_train)
  x_testb  <- model.matrix(~ . -1, data = x_test)
  options(na.action='na.omit')
  dtrain <- xgb.DMatrix(data = x_trainb, label = y_train)
  dtest  <- xgb.DMatrix(data = x_testb, label = y_test)

  # internally split train to train2 + validation with 80/20 split
  set.seed(456)
  val_idx <- sample(1:nrow(x_train), 0.2 * nrow(x_train))
  x_train2 <- x_train[-val_idx, ]
  y_train2 <- y_train[-val_idx]
  x_val <- x_train[val_idx, ]
  y_val <- y_train[val_idx]

  options(na.action='na.pass')
  x_train2b <- model.matrix(~ . -1, data = x_train2)
  x_valb   <- model.matrix(~ . -1, data = x_val)
  options(na.action='na.omit')
  dtrain2 <- xgb.DMatrix(data = x_train2b, label = y_train2)
  dval   <- xgb.DMatrix(data = x_valb, label = y_val)

  time_vec <- c()
  # Bayesian optimization on Train2 -> Validation
  objective_function <- function(eta, max_split_levels,
                                 min_node_size) {
    start_time <- Sys.time()
    max_split_levels <- round(max_split_levels)
    min_node_size    <- round(min_node_size)

    model <- xgb.train(
      data = dtrain2,
      nrounds = ITERATIONS,
      eta = eta,
      max_depth = max_split_levels,
      min_child_weight = min_node_size,
      objective = "reg:squarederror",
      eval_metric = "rmse",
      verbose = 0
    )
    elapsed <- as.numeric(difftime(Sys.time(), start_time, units = "secs"))
    time_vec <<- c(time_vec, elapsed)
    preds <- predict(model, dval)
    score <- sqrt(mean((preds - y_val)^2))
    # need negative since BayesianOptimization maximizes
    list(Score = -score)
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
  data.frame(bayes_opt$History)

  # Retrain full model using best params (train2 + validation)
  final_model <- xgb.train(
    data = dtrain,
    nrounds = ITERATIONS,
    eta = best_params["eta"],
    max_depth = round(best_params["max_split_levels"]),
    min_child_weight = round(best_params["min_node_size"]),
    objective = "reg:squarederror",
    eval_metric = "rmse",
    verbose = 0
  )
  test_preds <- predict(final_model, dtest)
  test_score <- sqrt(mean((test_preds - y_test)^2))
  train_preds <- predict(final_model, dtrain)
  train_score <- sqrt(mean((train_preds - y_train)^2))

  # save history, final model
  saveRDS(final_model, file.path(MODEL_OUTPUT_FOLDER, paste0(prefix, "_fold_", k, ".rds")))
  history <- bayes_opt$History
  history$Time <- time_vec
  write.csv(data.frame(history), file.path(OUTPUT_FOLDER, paste0(prefix, "_fold_", k, "_history.csv")), row.names = FALSE)
  # save best params, along with train and test score
  best_params_df <- as.data.frame(t(best_params))
  best_params_df$train_rmse <- train_score
  best_params_df$test_rmse <- test_score
  write.csv(best_params_df, file.path(OUTPUT_FOLDER, paste0(prefix, "_fold_", k, "_best_params.csv")), row.names = FALSE)
}

