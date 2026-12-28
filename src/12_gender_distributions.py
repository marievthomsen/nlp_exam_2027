import pandas as pd

full = pd.read_csv("../Data/speeches_with_masking.csv")  
test = pd.read_csv("../Data/test_data.csv")

# Full dataset
full_counts = pd.crosstab(full["group"], full["gender"])
full_n = full_counts.sum(axis=1)
full_table = pd.DataFrame({
    "overall_n": full_n,
    "overall_pct_male": 100 * full_counts["dreng"] / full_n,
    "overall_pct_female": 100 * full_counts["pige"] / full_n,
})

# Test set
test_counts = pd.crosstab(test["group"], test["gender"])
test_n = test_counts.sum(axis=1)
test_table = pd.DataFrame({
    "test_n": test_n,
    "test_pct_male": 100 * test_counts["dreng"] / test_n,
    "test_pct_female": 100 * test_counts["pige"] / test_n,
})

# Saving
test_table.to_csv("../Results/test_gender_distribution.csv")
full_table.to_csv("../Results/full_gender_distribution.csv")

