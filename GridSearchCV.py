# ---------------------------------------------------------------
# MEDICAL INSURANCE COST PREDICTION USING SUPPORT VECTOR REGRESSION (SVR)
# WITH GRIDSEARCHCV HYPERPARAMETER OPTIMIZATION
# ---------------------------------------------------------------
# Author: Yeabsira Tesfaye
# Department of Computer Science, Addis Ababa University
# ---------------------------------------------------------------

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import time

# ---------------------------------------------------------------
# 1. Load and prepare dataset
# ---------------------------------------------------------------
start_time = time.time()
data = pd.read_csv("medical_insurance.csv")

# Drop non-predictive ID columns
if "person_id" in data.columns:
    data = data.drop(columns=["person_id"])

# Handle missing values in 'alcohol_freq'
if "alcohol_freq" in data.columns:
    data["alcohol_freq"] = data["alcohol_freq"].fillna("Unknown")

print("✅ Data loaded and cleaned successfully.")
print(f"Original shape: {data.shape}")

# ---------------------------------------------------------------
# 2. Sample data for faster processing
# ---------------------------------------------------------------
sample_size = 10000
if len(data) > sample_size:
    data = data.sample(n=sample_size, random_state=42)
print(f"Sampled dataset shape: {data.shape}")

# ---------------------------------------------------------------
# 3. Separate features and target
# ---------------------------------------------------------------
target_col = "annual_medical_cost"
if target_col not in data.columns:
    raise ValueError(f"Target column '{target_col}' not found!")

X = data.drop(columns=[target_col])
y = data[target_col]

# ---------------------------------------------------------------
# 4. Encode categorical features
# ---------------------------------------------------------------
X = pd.get_dummies(X, drop_first=True)
print(f"After encoding, feature shape: {X.shape}")

# ---------------------------------------------------------------
# 5. Scale numerical features
# ---------------------------------------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------------------------------------------------------
# 6. Split into train and test sets
# ---------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)
print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")

# ---------------------------------------------------------------
# 7. GridSearchCV for SVR hyperparameter tuning
# ---------------------------------------------------------------
print("\n🔍 Performing GridSearchCV for optimal parameters...")

# Define parameter grid (small but effective)
param_grid = {
    'C': [1, 10, 50, 100],
    'gamma': ['scale', 0.1, 0.01],
    'epsilon': [0.1, 0.2, 0.5]
}

# Create base SVR model
svr = SVR(kernel='rbf')

# Perform Grid Search
grid_search = GridSearchCV(
    estimator=svr,
    param_grid=param_grid,
    scoring='r2',
    cv=3,
    n_jobs=-1,
    verbose=2
)

grid_search.fit(X_train, y_train)

# ---------------------------------------------------------------
# 8. Retrieve best model and parameters
# ---------------------------------------------------------------
best_svr = grid_search.best_estimator_
print("\n✅ GridSearchCV completed!")
print(f"Best Parameters: {grid_search.best_params_}")
print(f"Best Cross-Validation R² Score: {grid_search.best_score_:.4f}")

# ---------------------------------------------------------------
# 9. Evaluate best model on test data
# ---------------------------------------------------------------
y_pred = best_svr.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n--- FINAL MODEL PERFORMANCE ---")
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Root Mean Square Error (RMSE): {rmse:.2f}")
print(f"R² Score: {r2:.4f}")

# ---------------------------------------------------------------
# 10. Visualize predictions
# ---------------------------------------------------------------
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, color='blue', alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel("Actual Annual Medical Cost")
plt.ylabel("Predicted Annual Medical Cost")
plt.title("Actual vs Predicted Annual Medical Cost (Optimized SVR)")
plt.grid(True)
plt.show()

# ---------------------------------------------------------------
# 11. Save predictions
# ---------------------------------------------------------------
results = pd.DataFrame({"Actual": y_test.values, "Predicted": y_pred})
results.to_csv("svr_predictions_optimized.csv", index=False)

end_time = time.time()
print(f"\n⏱️ Total runtime: {(end_time - start_time):.2f} seconds")
print("✅ Predictions saved to 'svr_predictions_optimized.csv'.")