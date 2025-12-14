# ============================================================
# PASSWORD STRENGTH PREDICTOR - REGRESSION MODELS (with Gaussian Process)
# ============================================================

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# 1️⃣ LOAD THE DATASETS
# ============================================================

train_path = r"C:/Users/ROSHNI/Desktop/ML PROJECT SEM V - Version2/feature_extracted_train.csv"
test_path = r"C:/Users/ROSHNI/Desktop/ML PROJECT SEM V - Version2/feature_extracted_test.csv"

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

# Drop unwanted columns
drop_cols = ['username', 'password', 'cipher_password']
train_df = train_df.drop(columns=[c for c in drop_cols if c in train_df.columns])
test_df = test_df.drop(columns=[c for c in drop_cols if c in test_df.columns])

# ============================================================
# 2️⃣ DEFINE FEATURES AND TARGET VARIABLE
# ============================================================

target = 'strength_score'
features = [col for col in train_df.columns if col != target]

X_train = train_df[features]
y_train = train_df[target]
X_test = test_df[features]
y_test = test_df[target]

# ============================================================
# 3️⃣ MODEL 1 — LINEAR REGRESSION
# ============================================================

print("\n===== LINEAR REGRESSION =====")

lin_reg = LinearRegression()
lin_reg.fit(X_train, y_train)

y_pred_lr = lin_reg.predict(X_test)

mse_lr = mean_squared_error(y_test, y_pred_lr)
r2_lr = r2_score(y_test, y_pred_lr)

print(f"Mean Squared Error: {mse_lr:.4f}")
print(f"R² Score: {r2_lr:.4f}")

# ============================================================
# 4️⃣ MODEL 2 — RANDOM FOREST REGRESSION
# ============================================================

print("\n===== RANDOM FOREST REGRESSION =====")

rf_reg = RandomForestRegressor(
    n_estimators=200, random_state=42, max_depth=10, n_jobs=-1
)
rf_reg.fit(X_train, y_train)

y_pred_rf = rf_reg.predict(X_test)

mse_rf = mean_squared_error(y_test, y_pred_rf)
r2_rf = r2_score(y_test, y_pred_rf)

print(f"Mean Squared Error: {mse_rf:.4f}")
print(f"R² Score: {r2_rf:.4f}")

# ============================================================
# 5️⃣ MODEL 3 — GAUSSIAN PROCESS REGRESSOR
# ============================================================

print("\n===== GAUSSIAN PROCESS REGRESSOR =====")

# Define kernel (combination of RBF and Constant)
kernel = C(1.0, (1e-3, 1e3)) * RBF(length_scale=1.0)

gpr_reg = GaussianProcessRegressor(kernel=kernel, random_state=42, alpha=0.01)
gpr_reg.fit(X_train, y_train)

y_pred_gpr = gpr_reg.predict(X_test)

mse_gpr = mean_squared_error(y_test, y_pred_gpr)
r2_gpr = r2_score(y_test, y_pred_gpr)

print(f"Mean Squared Error: {mse_gpr:.4f}")
print(f"R² Score: {r2_gpr:.4f}")

# ============================================================
# 6️⃣ COMPARE MODEL PERFORMANCE
# ============================================================

print("\n===== MODEL COMPARISON =====")
results = {
    "Linear Regression": r2_lr,
    "Random Forest Regressor": r2_rf,
    "Gaussian Process Regressor": r2_gpr
}

for model, score in results.items():
    print(f"{model} → R² Score: {score:.4f}")

best_model_name = max(results, key=results.get)
print(f"\n🏆 Best Performing Model: {best_model_name}")

# ============================================================
# 7️⃣ SAVE MODELS
# ============================================================

joblib.dump(lin_reg, "linear_regression_model.pkl")
joblib.dump(rf_reg, "random_forest_model.pkl")
joblib.dump(gpr_reg, "gaussian_process_model.pkl")

print("\n✅ All models trained and saved successfully!")
