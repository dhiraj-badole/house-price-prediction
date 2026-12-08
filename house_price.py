import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# 1. Load the dataset
housing = fetch_california_housing(as_frame=True)
df = housing.frame

print("First 5 rows of data:")
print(df.head())

# 2. Separate Features (X) and Target Price (y)
# Note: MedHouseVal is in units of $100,000
X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]

# 3. Split into Training (80%) and Testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Train Model 1: Simple Baseline (Linear Regression)
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
lr_preds = lr_model.predict(X_test)

# 5. Train Model 2: Stronger Model (Random Forest)
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_preds = rf_model.predict(X_test)


# 6. Evaluate and Compare Both Models
def evaluate(name, y_true, y_pred):
  rmse = np.sqrt(mean_squared_error(y_true, y_pred))
  r2 = r2_score(y_true, y_pred)
  print(f"\n--- {name} ---")
  print(f"RMSE (Average Error): ${rmse * 100000:,.2f}")
  print(f"R² Score (Accuracy):  {r2:.2f}")


evaluate("Linear Regression", y_test, lr_preds)
evaluate("Random Forest", y_test, rf_preds)

# 7. Make a single test prediction using the first house in X_test
sample_house = X_test.iloc[[0]]
predicted_price = rf_model.predict(sample_house)[0] * 100000
actual_price = y_test.iloc[0] * 100000

print(f"\nSample House Prediction: ${predicted_price:,.2f}")
print(f"Actual House Price:      ${actual_price:,.2f}")

import matplotlib.pyplot as plt

# Chart 1: Actual vs. Predicted Prices
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.scatter(y_test * 100000, rf_preds * 100000, alpha=0.3, color="teal")
plt.plot([0, 500000], [0, 500000], "--r", linewidth=2)  # Perfect prediction line
plt.xlabel("Actual Price ($)")
plt.ylabel("Predicted Price ($)")
plt.title("Actual vs. Predicted House Prices")

# Chart 2: Feature Importance
plt.subplot(1, 2, 2)
importances = pd.Series(rf_model.feature_importances_, index=X.columns)
importances.sort_values().plot(kind="barh", color="coral")
plt.xlabel("Importance Score")
plt.title("Which Features Affect Price Most?")

plt.tight_layout()
plt.show()
