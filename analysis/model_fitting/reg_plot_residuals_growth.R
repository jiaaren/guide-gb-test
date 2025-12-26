setwd("/Users/jkhong/Desktop/guide-gb-test")
path_guidegb <- "R"
path_data <- "data"
path_models <- "model-rds"
ITERATIONS = 1000

# Load all functions into current session
for (f in list.files(path_guidegb, full.names = TRUE)) {
  source(f)
}

# fix fold and subfolder (i.e. dataset)
preds_ids <- c("reg_boston", "reg_friedman", "reg_student", "reg_avian", "reg_melbourne")
subfolder <- "reg_boston"
prefix <- substr(subfolder, 5, nchar(subfolder))
fold <- 1

data_path <- file.path(path_data, subfolder, paste0(prefix, "_5fold.csv"))
data <- read.csv(data_path)
fold_cols <- (ncol(data) - 7 + 1):ncol(data)
x <- data[,-fold_cols]
y <- data$y
train_x <- x[data$fold != fold,]
train_y <- y[data$fold != fold]

model_path <- file.path(path_models, subfolder, paste0("guidegb_fold_",fold,".rds"))
model <- readRDS(model_path)
preds <- predict(model, train_x, n_trees=1:1000)

its <- c(1, 20, 40, 80, 160, 180)
# its <- c(1, 2, 3, 4, 5, 80)
par(mfrow=c(3,2))
ylim <- c(min(train_y), max(train_y))
for (it in its) {

pred <- preds[,it]

plot(train_y, pred, ylim=ylim, main=paste("Iteration", it),
     xlab = "true", ylab = "predicted", pch = 3, col = "blue", cex=0.75, lwd=0.5)
abline(b=1,a=0, col="red")
}



