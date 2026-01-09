results_path <- "/Users/jkhong/Desktop/guide-gb-test/analysis/evaluation/results"

# regression datasets
df_complexity <- data.frame(matrix(ncol = 0, nrow = 5))

datasets <- c("reg_boston", "reg_student", "reg_avian", "reg_friedman", "reg_concrete", "reg_melbourne")
for (prefix in datasets) {
  complexity_vec <- c()
  for (fold in 1:5) {
    filename <- file.path(results_path, prefix, paste0("guidegb_fold_", fold, "_best_params.csv"))
    df <- read.csv(filename)
    complexity <- unique(df$complexity)
    complexity_vec <- c(complexity_vec, complexity)
    }
    df_complexity[prefix] <- complexity_vec
}
rownames(df_complexity) <- paste0("Fold_", 1:5)
df_complexity

