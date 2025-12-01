
# ---------------------------------------------------------------
# MEDICAL INSURANCE COST PREDICTION USING SUPPORT VECTOR REGRESSION (SVR)
# Optimized version for large datasets (random sampling for speed)
# ---------------------------------------------------------------
# Author: Yeabsira Tesfaye
# Department of Computer Science, Addis Ababa University
# ---------------------------------------------------------------

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import time
# Load dataset
start_time = time.time()
data = pd.read_csv("medical_insurance.csv")

# Drop non-predictive identifier column
if "person_id" in data.columns:
    data = data.drop(columns=["person_id"])

# Handle missing values in alcohol_freq (fill with "Unknown")
if "alcohol_freq" in data.columns:
    data["alcohol_freq"] = data["alcohol_freq"].fillna("Unknown")

print("✅ Dataset loaded and cleaned successfully.")
print(f"Original shape: {data.shape}")
# Sample a smaller subset to speed up SVR training
# SVR is O(n²), so we’ll use 10,000 samples to train efficiently
sample_size = 10000
if len(data) > sample_size:
    data = data.sample(n=sample_size, random_state=42)
print(f"Sampled dataset shape: {data.shape}")
# 4. Separate features (X) and target (y)
target_col = "annual_medical_cost"
if target_col not in data.columns:
    raise ValueError(f"Target column '{target_col}' not found in dataset!")

X = data.drop(columns=[target_col])
y = data[target_col]

# Encode categorical features
X = pd.get_dummies(X, drop_first=True)
print(f"After encoding, feature shape: {X.shape}")

# Scale numerical features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)
print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")


# Train SVR model (RBF kernel)
print("\n⏳ Training the SVR model... (this may take a few minutes)")
svr = SVR(kernel='rbf', C=100, gamma='scale', epsilon=0.1)
svr.fit(X_train, y_train)
print("✅ Model training completed!")


# Model prediction
y_pred = svr.predict(X_test)

# Evaluate model performance
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n--- MODEL PERFORMANCE ---")
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Root Mean Square Error (RMSE): {rmse:.2f}")
print(f"R² Score: {r2:.4f}")

# Visualization
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.5, color='blue')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.title("Actual vs Predicted Annual Medical Cost (SVR)")
plt.xlabel("Actual Cost")
plt.ylabel("Predicted Cost")
plt.grid(True)
plt.show()

# Save predictions
results = pd.DataFrame({"Actual": y_test.values, "Predicted": y_pred})
results.to_csv("svr_predictions.csv", index=False)

end_time = time.time()
print(f"\n⏱️ Total runtime: {(end_time - start_time):.2f} seconds")
print("✅ Predictions saved to 'svr_predictions.csv'.")