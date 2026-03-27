import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ----------------------------
# Config
# ----------------------------
INPUT_CSV = "mumbai_pixels_dataset.csv"
OUTPUT_PRED_CSV = "uhi_predictions_cart_gridsearch.csv"
RURAL_NDVI_THRESHOLD = 0.4
TEST_SIZE = 0.2
RANDOM_STATE = 42

# ----------------------------
# Load dataset
# ----------------------------
try:
    df = pd.read_csv(INPUT_CSV)
except FileNotFoundError:
    raise SystemExit(f"Error: '{INPUT_CSV}' not found.")

if not {'ndvi', 'ndbi', 'lst'}.issubset(df.columns):
    raise SystemExit("Error: dataset must have columns: ndvi, ndbi, lst")

# ----------------------------
# Compute UHI
# ----------------------------
rural_mask = df['ndvi'] > RURAL_NDVI_THRESHOLD
rural_mean_lst = df.loc[rural_mask, 'lst'].mean() if rural_mask.sum() > 0 else df['lst'].mean()
df['uhi'] = df['lst'] - rural_mean_lst

print(f"Computed rural mean LST = {rural_mean_lst:.2f} °C")
print("UHI column added to dataset.")

# ----------------------------
# Features & Target
# ----------------------------
X = df[['ndvi', 'ndbi']]
y = df['uhi']

# ----------------------------
# Train/Test Split
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
print(f"Dataset: {len(df)} pixels → Train: {len(X_train)}, Test: {len(X_test)}")

# ----------------------------
# GridSearchCV for CART
# ----------------------------
param_grid = {
    "max_depth": [5, 10, 15, 20, None],
    "min_samples_leaf": [1, 5, 10, 20],
    "ccp_alpha": [0.0, 0.001, 0.01]
}

cart = DecisionTreeRegressor(random_state=RANDOM_STATE)

grid_search = GridSearchCV(
    estimator=cart,
    param_grid=param_grid,
    cv=3,
    scoring="r2",
    n_jobs=-1,
    verbose=2
)

grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_
print("\nBest CART parameters found:", grid_search.best_params_)

# ----------------------------
# Predictions & Evaluation
# ----------------------------
y_pred = best_model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# sMAPE
eps = 1e-10
smape = 100.0 * np.mean(2.0 * np.abs(y_test - y_pred) / (np.abs(y_test) + np.abs(y_pred) + eps))

# Percent within tolerances
abs_errors = np.abs(y_test - y_pred)
percent_within_1C = 100.0 * np.mean(abs_errors <= 1.0)
percent_within_2C = 100.0 * np.mean(abs_errors <= 2.0)

print("\n--- Tuned CART Model Evaluation for UHI Prediction ---")
print(f"RMSE: {rmse:.3f} °C")
print(f"MAE: {mae:.3f} °C")
print(f"R²: {r2:.3f}")
print(f"sMAPE: {smape:.2f}%")
print(f"Percent of test pixels with error ≤ 1°C: {percent_within_1C:.2f}%")
print(f"Percent of test pixels with error ≤ 2°C: {percent_within_2C:.2f}%")

# ----------------------------
# Save predictions
# ----------------------------
out_df = X_test.copy()
out_df['actual_uhi'] = y_test.values
out_df['predicted_uhi'] = y_pred
out_df['abs_error'] = abs_errors
out_df.to_csv(OUTPUT_PRED_CSV, index=False)
print(f"\nPredictions saved to {OUTPUT_PRED_CSV}")
