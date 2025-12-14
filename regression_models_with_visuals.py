# ============================================================
# PASSWORD STRENGTH PREDICTOR - REGRESSION MODELS 
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import warnings
warnings.filterwarnings("ignore")

# ================================================
# 1️. LOAD DATASETS
# ================================================
train_path = r"C:/Users/ROSHNI/Desktop/ML PROJECT SEM V - Version2/feature_extracted_train.csv"
test_path = r"C:/Users/ROSHNI/Desktop/ML PROJECT SEM V - Version2/feature_extracted_test.csv"

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

# Drop columns not used as features
drop_cols = ['username', 'password', 'cipher_password']
train_df = train_df.drop(columns=[c for c in drop_cols if c in train_df.columns])
test_df = test_df.drop(columns=[c for c in drop_cols if c in test_df.columns])

# ================================================
# 2️. DEFINE FEATURES AND TARGET VARIABLE
# ================================================
target = 'strength_score'
features = [col for col in train_df.columns if col != target]

X_train = train_df[features]
y_train = train_df[target]
X_test = test_df[features]
y_test = test_df[target]

# ================================================
# 3️. LINEAR REGRESSION
# ================================================
print("\n===== LINEAR REGRESSION =====")
lin_reg = LinearRegression()
lin_reg.fit(X_train, y_train)

y_pred_lr = lin_reg.predict(X_test)
mse_lr = mean_squared_error(y_test, y_pred_lr)
r2_lr = r2_score(y_test, y_pred_lr)

print(f"MSE: {mse_lr:.4f}")
print(f"R²: {r2_lr:.4f}")

# ================================================
# 4️. RANDOM FOREST REGRESSION
# ================================================
print("\n===== RANDOM FOREST REGRESSION =====")
rf_reg = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)
rf_reg.fit(X_train, y_train)

y_pred_rf = rf_reg.predict(X_test)
mse_rf = mean_squared_error(y_test, y_pred_rf)
r2_rf = r2_score(y_test, y_pred_rf)

print(f"MSE: {mse_rf:.4f}")
print(f"R²: {r2_rf:.4f}")

# ================================================
# 5️. GAUSSIAN PROCESS REGRESSOR
# ================================================
print("\n===== GAUSSIAN PROCESS REGRESSOR =====")
# Define kernel (RBF + Constant)
kernel = C(1.0, (1e-3, 1e3)) * RBF(length_scale=1.0)

gpr_reg = GaussianProcessRegressor(kernel=kernel, alpha=0.01, random_state=42)
gpr_reg.fit(X_train, y_train)

y_pred_gpr = gpr_reg.predict(X_test)
mse_gpr = mean_squared_error(y_test, y_pred_gpr)
r2_gpr = r2_score(y_test, y_pred_gpr)

print(f"MSE: {mse_gpr:.4f}")
print(f"R²: {r2_gpr:.4f}")

# ================================================
# 6️. COMPARE RESULTS
# ================================================
print("\n===== MODEL COMPARISON =====")
print(f"Linear Regression R²: {r2_lr:.4f}")
print(f"Random Forest R²: {r2_rf:.4f}")
print(f"Gaussian Process R²: {r2_gpr:.4f}")

results = {
    "Linear Regression": r2_lr,
    "Random Forest": r2_rf,
    "Gaussian Process": r2_gpr
}
best_model = max(results, key=results.get)
print(f" Best Performing Model: {best_model}")

# ================================================
# 7️. VISUALIZE PREDICTIONS
# ================================================
plt.figure(figsize=(6, 6))
plt.scatter(y_test, y_pred_lr, color='blue', alpha=0.6, label='Linear Regression')
plt.scatter(y_test, y_pred_rf, color='green', alpha=0.6, label='Random Forest')
plt.scatter(y_test, y_pred_gpr, color='red', alpha=0.6, label='Gaussian Process')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', label='Ideal Line')
plt.xlabel('Actual Strength Score')
plt.ylabel('Predicted Strength Score')
plt.title('Actual vs Predicted Password Strength (All Models)')
plt.legend()
plt.grid(True)
plt.show()

# ================================================
# 8️. FEATURE IMPORTANCE (RANDOM FOREST)
# ================================================
importances = rf_reg.feature_importances_
indices = sorted(range(len(importances)), key=lambda i: importances[i], reverse=True)

plt.figure(figsize=(8, 5))
plt.bar([features[i] for i in indices], [importances[i] for i in indices], color='orange')
plt.title('Feature Importance (Random Forest)')
plt.xlabel('Features')
plt.ylabel('Importance')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ================================================
# 9️. SAVE MODELS
# ================================================
joblib.dump(lin_reg, "linear_regression_model.pkl")
joblib.dump(rf_reg, "random_forest_model.pkl")
joblib.dump(gpr_reg, "gaussian_process_model.pkl")

print("\n All models saved successfully.")
