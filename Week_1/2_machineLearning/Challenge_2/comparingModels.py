import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

#Creating a sample Dataset
np.random.seed(42)
students = 40
study_hours = np.random.randint(1, 11, students)
#result will have pass or fail
result = np.random.choice(['Pass', 'Fail'], size=students, p=[0.7, 0.3])

#np.chioce(['Pass', 'Fail'], size=students, p=[0.7, 0.3]) generates an array of random choices between 'Pass' and 'Fail' for the number of students specified. The parameter p=[0.7, 0.3] indicates that there is a 70% chance of selecting 'Pass' and a 30% chance of selecting 'Fail'. This simulates the outcome of students based on their study hours.


df = pd.DataFrame({
    'Study Hours': study_hours.round(1),
    'Result': result
})

df.to_csv('Challenge_2/student_result_data.csv', index=False)



# Dataset
df = pd.read_csv("Challenge_2/student_result_data.csv")

X = df[["Study Hours"]]
# Regression models and regression metrics need a numeric target.  Represent
# each outcome as a pass indicator: Pass = 1 and Fail = 0.
y = df["Result"].map({"Fail": 0, "Pass": 1})

# Same training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Models
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(max_depth=3, random_state=42),
    "Random Forest": RandomForestRegressor(
        n_estimators=100, max_depth=3, random_state=42
    )
}

# Compare models
for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print(f"\nModel: {name}")
    print(f"MAE: {mae:.2f}")
    print(f"R2 Score: {r2:.2f}")
