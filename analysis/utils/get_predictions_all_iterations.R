setwd("/Users/jkhong/Desktop/guide-gb-test")
path_guidegb <- "R"
path_models <- "model-rds"
path_data <- "data"
path_pred <- "prediction"

# Load all functions into current session
for (f in list.files(path_guidegb, full.names = TRUE)) {
  source(f)
}

ITERATIONS <- 1000
# just get fold 1 predictions
fold <- 1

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

    # fold <- 1
    fold_id <- paste0("fold_", fold)
    model_path <- file.path(path_models, subfolder, paste0("guidegb_",fold_id,".rds"))
    model <- readRDS(model_path)
    # predict all
    pred_all <- predict(model, x, n_trees=1:ITERATIONS)
    colnames(pred_all) <- 1:ITERATIONS
    base <- cbind(base,pred_all)

    print(paste(prefix, fold_id))
    write.csv(base, file.path(path_pred, paste0(subfolder, "_", fold_id, ".csv")), row.names=FALSE)
}
