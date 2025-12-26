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
preds_ids <- c("bin_bcancer", "bin_churn", "bin_alz", "bin_credit", "bin_attrition", "bin_bankrupt")
subfolder <- "bin_bcancer"
prefix <- substr(subfolder, 5, nchar(subfolder))
fold <- 1
breaks = 10

data_path <- file.path(path_data, subfolder, paste0(prefix, "_5fold.csv"))
data <- read.csv(data_path)
fold_cols <- (ncol(data) - 7 + 1):ncol(data)
x <- data[,-fold_cols]
y <- data$y
train_x <- x[data$fold != fold,]
train_y <- y[data$fold != fold]

model_path <- file.path(path_models, subfolder, paste0("guidegb_fold_",fold,".rds"))
model <- readRDS(model_path)

a <- predict(model, train_x, n_trees=1:1000)
preds <- apply(a, 2, function(z){1/(1+exp(-z))})

its <- c(1, 5, 10, 20, 40, 80)
par(mfrow=c(3,2))
ymax <- nrow(preds[train_y == 0,]) + 50
for (it in its) {

pred <- preds[,it]

brks <- seq(0, 1, length.out = breaks + 1)
h0 <- hist(pred[train_y == 0], breaks = brks, plot = FALSE)
h1 <- hist(pred[train_y == 1], breaks = brks, plot = FALSE)
# ymax <- max(h0$counts, h1$counts)


hist(pred[train_y == 0], breaks = brks, border = NA,
     col = rgb(0, 0, 1, 0.5), xlim = c(0, 1), ylim = c(0, ymax),
     main = paste("Iteration", it), xlab = "Predicted Probability")
hist(pred[train_y == 1], breaks = brks, border = NA,
     col = rgb(1, 0, 0, 0.5), add = TRUE)
# legend("topright", legend = c("True negative class", "True positive class"),
#        fill = c(rgb(0,0,1,0.5), rgb(1,0,0,0.5)))
abline(v = 0.5, col = "darkgreen", lty = 2, lwd = 1.5)
}
