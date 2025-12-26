path_guidegb <- "/home/jiaren/ggb/R"
path_models <- "/home/jiaren/cv/model"
path_data <- "/home/jiaren/cv/data"
path_output <- "/home/jiaren/cv/output"
path_pred <- "/home/jiaren/cv/prediction"

# Load all functions into current session
for (f in list.files(path_guidegb, full.names = TRUE)) {
  source(f)
}

ITERATIONS <- 1000

subfolder
substr(subfolder, 5, nchar(subfolder))

# get predictions
subfolders <- c("reg_boston", "reg_friedman", "reg_concrete", "reg_student","reg_melbourne", "reg_avian",
                "bin_bcancer", "bin_churn", "bin_alz", "bin_attrition", "bin_credit", "bin_bankrupt")
for (subfolder in subfolders) {
    # prefix <- "boston"
    prefix <- substr(subfolder, 5, nchar(subfolder))
    # load data
    data_path <- file.path(path_data, subfolder, paste0(prefix, "_5fold.csv"))
    data <- read.csv(data_path)
    fold_cols <- (ncol(data) - 7 + 1):ncol(data)
    x <- data[,-fold_cols]
    y <- data$y
    base <- data[,fold_cols]

    for (fold in 1:5) {
    # fold <- 1
    fold_id <- paste0("fold_", fold)
    model_path <- file.path(path_models, subfolder, paste0("guidegb_",fold_id,".rds"))
    model <- readRDS(model_path)
    # read best params metrics, to obtain best iterations
    best_params <- file.path(path_output, subfolder, paste0("guidegb_",fold_id,"_best_params.csv"))
    met <- read.csv(best_params)
    best_it <- met[which(met$set == "test_best"), "iterations"]

    # predict best
    pred <- predict(model, x, n_trees=best_it)
    base[paste0(fold_id,"_pred")] <- pred

    # predict all
    pred_all <- predict(model, x, n_trees=ITERATIONS)
    base[paste0(fold_id,"_pred_all")] <- pred_all

    print(paste(prefix, fold_id))
    }
    write.csv(base, file.path(path_pred, paste0(subfolder, ".csv")), row.names=FALSE)
}
