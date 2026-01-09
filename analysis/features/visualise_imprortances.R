gbm <- read.csv("/Users/jkhong/Desktop/guide-gb-test/analysis/features/gbm_permutation_importance_matrix.csv")
xgb <- read.csv("/Users/jkhong/Desktop/guide-gb-test/analysis/features/xgboost_permutation_importance_matrix.csv")
ggb <- read.csv("/Users/jkhong/Desktop/guide-gb-test/analysis/features/guidegb_permutation_importance_matrix.csv")

library(ggplot2)
library(dplyr)

# Calculate mean importance (difference from baseline) for each feature
calc_importance <- function(df) {
  baseline <- mean(df$baseline)
  importance <- colMeans(df[, -1]) - baseline  # Exclude baseline column
  data.frame(
    feature = names(importance),
    importance = importance
  )
}

gbm_imp <- calc_importance(gbm) %>% mutate(model = "GBM")
xgb_imp <- calc_importance(xgb) %>% mutate(model = "XGBoost")
ggb_imp <- calc_importance(ggb) %>% mutate(model = "GuideGB")

# Combine and prepare data (sort by GuideGB importance)
combined <- bind_rows(gbm_imp, xgb_imp, ggb_imp) %>%
  left_join(ggb_imp %>% select(feature, ggb_importance = importance), by = "feature") %>%
  mutate(feature = reorder(feature, ggb_importance))

# Create side-by-side bar plot
ggplot(combined, aes(x = importance, y = feature, fill = model)) +
  geom_col(position = position_dodge(width = 0.8), width = 0.7) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "gray50") +
  scale_fill_manual(values = c("GBM" = "#1f77b4", "XGBoost" = "#ff7f0e", "GuideGB" = "#2ca02c")) +
  labs(
    title = "Permutation Feature Importance Comparison",
    subtitle = "Mean increase in error when feature is permuted",
    x = "Importance (increase in error from baseline)",
    y = "Feature",
    fill = "Model"
  ) +
  theme_minimal() +
  theme(
    legend.position = "top",
    panel.grid.minor = element_blank(),
    plot.title = element_text(face = "bold")
  )

# Second visualization: Selected features with custom order
exclude_features <- c("Car", "Method", "Bedroom2", "SellerG", "YearBuilt", "Bathroom", "Propertycount")
feature_order <- c("Type", "Rooms", "Postcode", "Lattitude", "Longtitude","Suburb", "Regionname",
                   "Distance", "Landsize", "BuildingArea", "CouncilArea",
                   "Car", "Method", "Bedroom2", "SellerG", "YearBuilt", "Bathroom", "Propertycount")

combined_filtered <- bind_rows(gbm_imp, xgb_imp, ggb_imp) %>%
  # filter(!feature %in% exclude_features) %>%
  mutate(feature = factor(feature, levels = feature_order))

ggplot(combined_filtered, aes(x = feature, y = importance, fill = model)) +
  geom_col(position = position_dodge(width = 0.8), width = 0.7) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "gray50") +
  scale_fill_manual(values = c("GBM" = "#1f77b4", "XGBoost" = "#ff7f0e", "GuideGB" = "#2ca02c")) +
  labs(
    title = "Permutation Feature Importance Comparison (Selected Features)",
    subtitle = "Mean increase in error when feature is permuted",
    x = "Feature",
    y = "Importance (increase in error from baseline)",
    fill = "Model"
  ) +
  theme_minimal() +
  theme(
    legend.position = "top",
    panel.grid.minor = element_blank(),
    plot.title = element_text(face = "bold"),
    axis.text.x = element_text(angle = 45, hjust = 1)
  )
