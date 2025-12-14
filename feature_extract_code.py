import pandas as pd

# --- file paths ---
train_path = r"C:/Users/Roshni/Desktop/ML PROJECT SEM V - Version2/train_dataset.csv"
test_path = r"C:/Users/Roshni/Desktop/ML PROJECT SEM V - Version2/test_dataset_caesar.csv"

# --- load datasets ---
train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

# --- columns to retain for regression ---
feature_cols = ['length', 'uppercase', 'lowercase', 'digits', 'symbols', 'spaces', 'entropy']
target_col = 'strength_score'

# --- extract only required features + target ---
train_features = train_df[feature_cols + [target_col]]
test_features = test_df[feature_cols + [target_col]]

# --- verify ---
print("Train columns:", train_features.columns.tolist())
print("Test columns:", test_features.columns.tolist())

# --- save cleaned feature-extracted versions ---
train_features.to_csv(r"C:/Users/Roshni/Desktop/ML PROJECT SEM V - Version2/feature_extracted_train.csv", index=False)
test_features.to_csv(r"C:/Users/Roshni/Desktop/ML PROJECT SEM V - Version2/feature_extracted_test.csv", index=False)

print(" Feature-extracted datasets created successfully.")
