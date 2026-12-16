import pandas as pd
import joblib

from sklearn.linear_model import LinearRegression

# 1. Load dataset
df = pd.read_csv("dataset.csv")

# 2. Select features
X = df[["study_hours", "sleep_hours"]]

# 3. Select target
y = df["marks"]

# 4. Create model
model = LinearRegression()

# 5. Train model on the complete dataset
model.fit(X, y)

# 6. Save trained model
joblib.dump(model, "model.joblib")

print("Model trained successfully!")
print("Model saved as model.joblib")
