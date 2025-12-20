rds_fp <- "/Users/jkhong/Desktop/guide-gb-test/analysis/features/reg_friedman-guidegb_fold_1.rds"
rds <- readRDS(rds_fp)

extract_splits <- function(func) {
    # Initialize a container for the conditions
    conditions <- character()
  
    # Define a recursive walker function
    walker <- function(expr) {
    # Check if the expression is a function call (like if, {, etc.)
        if (is.call(expr)) {
            # Check if the call is an 'if' statement
            if (expr[[1]] == as.name("if")) {
            # expr[[2]] is the condition part of 'if(condition) ...'
            # deparse turns the code object back into a string
            cond_text <- paste(deparse(expr[[2]]), collapse = " ")
            conditions <<- c(conditions, cond_text)
            # Recurse into the 'TRUE' block (the 3rd element)
            if (length(expr) >= 3) walker(expr[[3]])
            # Recurse into the 'ELSE' block (the 4th element), if it exists
            if (length(expr) == 4) walker(expr[[4]])
            } else {
            # If it's a block like '{ ... }' or other call, visit its arguments
            # We skip the first element because it's the function name (e.g., "{")
            lapply(as.list(expr)[-1], walker)
            }
        }
    }

    # Start walking the body of the function
    walker(body(func))

    return(conditions)
}


extract_splits_with_else <- function(func) {
  conditions <- character()
  
  walker <- function(expr) {
    if (is.call(expr)) {
      
      # Check if it is an IF statement
      if (expr[[1]] == as.name("if")) {
        
        # CHECK: Only proceed if it has 4 parts (if, cond, true, else)
        if (length(expr) == 4) {
          
          # 1. Capture the condition
          cond_text <- paste(deparse(expr[[2]]), collapse = " ")
          conditions <<- c(conditions, cond_text)
          
          # 2. Recurse into the 'TRUE' block
          walker(expr[[3]])
          
          # 3. Recurse into the 'ELSE' block
          walker(expr[[4]])
          
        } else {
          # If there is NO else statement (length is 3), we ignore this split.
          # However, we should still look inside the 'TRUE' block in case 
          # there are valid splits nested deeper inside it.
          if (length(expr) >= 3) walker(expr[[3]])
        }
        
      } else {
        # Standard recursion for non-if blocks (like '{')
        lapply(as.list(expr)[-1], walker)
      }
    }
  }
  
  walker(body(func))
  return(conditions)
}

# 1. Helper function to extract "X3" from "!is.na(X3) & ..."
get_feature_name <- function(condition_string) {
  # This regex looks for text inside 'is.na(...)'.
  # It captures any character that is NOT a closing parenthesis ')'
  feature <- sub(".*is\\.na\\(([^)]+)\\).*", "\\1", condition_string)
  return(feature)
}

# 2. Main Tabulation Function
tabulate_tree_features <- function(tree_list) {
  
  # Step A: Extract splits for every tree in the list
  # We use the function you verified: extract_splits_with_else
  all_splits_list <- lapply(tree_list, extract_splits_with_else)
  
  # Step B: Convert split strings into just feature names
  # Example: "!is.na(X3)..." becomes "X3"
  all_features_list <- lapply(all_splits_list, function(splits) {
    if (length(splits) == 0) return(character(0))
    sapply(splits, get_feature_name)
  })
  
  # Step C: Identify all unique features across ALL trees to define matrix columns
  unique_features <- unique(unlist(all_features_list))
  unique_features <- sort(unique_features) # Optional: sort alphabetically
  
  # Step D: Create the empty matrix (Iterations x Features)
  # Initialize with 0s
  feature_matrix <- matrix(0, 
                           nrow = length(tree_list), 
                           ncol = length(unique_features))
  colnames(feature_matrix) <- unique_features
  
  # Step E: Fill the matrix
  for (i in seq_along(all_features_list)) {
    features_in_tree <- all_features_list[[i]]
    
    if (length(features_in_tree) > 0) {
      # Count occurrences of each feature in this specific tree
      counts <- table(features_in_tree)
      
      # Assign counts to the correct columns in the current row
      feature_matrix[i, names(counts)] <- as.numeric(counts)
    }
  }
  
  return(feature_matrix)
}

tree <- rds$fit$trees[1]
str(tree)
extract_splits(tree[[1]])
extract_splits_with_else(tree[[1]])


full_tree_list <- rds$fit$trees 

# 2. Run the tabulation
feature_counts <- tabulate_tree_features(full_tree_list)
colnames(feature_counts)

# this to handle categorical columns
colnames(feature_counts) <- sapply(colnames(feature_counts), function(condition_string) sub("^\\s*([a-zA-Z0-9_.]+) %in%.*", "\\1", condition_string))

# 3. View the first few rows
head(feature_counts)
dim(feature_counts)

get_cumulative_proportions <- function(feature_matrix) {
  # 1. Calculate the cumulative sum for each feature (column-wise)
  #    This gives the total splits for feature X up to tree i
  feature_cumsum <- apply(feature_matrix, 2, cumsum)
  
  # 2. Calculate the total cumulative splits across ALL features at each step (row sums)
  #    This gives the total splits in the entire forest up to tree i
  total_cumsum <- rowSums(feature_cumsum)
  
  # 3. Divide to get proportions
  #    We handle potential division by zero if the first few trees have no splits
  cum_props <- feature_cumsum / total_cumsum
  
  # Replace NaNs with 0 (happens if total_cumsum is 0 at the start)
  cum_props[is.nan(cum_props)] <- 0
  
  return(cum_props)
}


cum_prop_matrix <- get_cumulative_proportions(feature_counts)
tail(cum_prop_matrix)



# --- 1. Sort the Data ---
# Extract the proportions from the final iteration (the last row)
final_proportions <- cum_prop_matrix[nrow(cum_prop_matrix), ]

# Get the order of indices that sorts these values from Highest to Lowest
# decreasing = TRUE ensures the largest value comes first (bottom of stack)
sort_order <- order(final_proportions, decreasing = TRUE)

# Reorder the matrix columns using this sort order
sorted_matrix <- cum_prop_matrix[, sort_order]

# Transpose for barplot (Features x Iterations)
data_for_plot <- t(sorted_matrix)

# --- 2. Setup Colors ---
# Use a distinct color palette
n_features <- nrow(data_for_plot)
n_iterations <- ncol(data_for_plot)
colors <- colorRampPalette(c("#8B0000", "#CD5C5C", "#F08080", "#FFA07A", "#FFD700", "#FFFACD"))(n_features)

# --- 3. Generate the Stacked Plot ---
barplot(data_for_plot, 
        col = colors, 
        border = NA,       # Removes borders for a smooth "area" look
        space = 0,         # Removes gaps between bars
        xlab = "Number of Trees (Iterations)", 
        ylab = "Cumulative Proportion",
        main = "Evolution of Feature Splits (Cumulative Proportion)",
        names.arg = 1:n_iterations,  # Label x-axis with iteration numbers
        xaxt = "n")        # Suppress default x-axis

# Add custom x-axis with fewer labels to avoid crowding
tick_positions <- seq(0, n_iterations, by = 100)
axis(1, at = tick_positions - 0.5, labels = tick_positions)

# --- 4. Add Legend ---
# We place the legend outside or in the corner so it doesn't cover the data
legend("topright", 
       legend = rownames(data_for_plot), 
       fill = colors, 
       bty = "n",          # No box around legend
       cex = 0.8)          # Slightly smaller text
