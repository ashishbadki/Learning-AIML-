#Training the model with the dataset created in 1_generateData.py

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

#LoadDataset
df = pd.read_csv('student_data.csv')

#Splitting the dataset into features (X) and target variable (y)
X = df[['Study Hours', 'Sleep Hours']]
y = df['Marks']

#Splitting the dataset into training and testing sets
X_train, X_test, y_train, y_test =train_test_split(
    X, 
    y, 
    test_size=0.2, 
    random_state=42)

#creating a Linear Regression model
model = LinearRegression()

#Training the model
model.fit(X_train, y_train)

#Making predictions on the test set
y_pred = model.predict(X_test)

#Evaluating the model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error: {mse}")
print(f"R-squared: {r2}")

#New data for prediction
new_data = pd.DataFrame({
    'Study Hours': [5, 8, 2],
    'Sleep Hours': [7, 6, 9]
})

#Making predictions on the new data
new_predictions = model.predict(new_data)

print("Predictions for new data:")
for i, pred in enumerate(new_predictions):
    print(f"Student {i+1}: Predicted Marks = {pred:.2f}")






#Comparing different models to find the best one for our dataset.


#old model: Only study hours

old_X = df[['Study Hours']]
old_y = df['Marks']

#Splitting the dataset into training and testing sets for the old model
old_X_train, old_X_test, old_y_train, old_y_test = train_test_split(
    old_X, 
    old_y, 
    test_size=0.2, 
    random_state=42)

old_model = LinearRegression()
old_model.fit(old_X_train, old_y_train)

old_predictions = old_model.predict(old_X_test)

#New model: Study hours and sleep hours
new_X = df[['Study Hours', 'Sleep Hours']]
new_y = df['Marks']

#Splitting the dataset into training and testing sets for the new model
new_X_train, new_X_test, new_y_train, new_y_test = train_test_split(
    new_X, 
    new_y, 
    test_size=0.2, 
    random_state=42)

new_model = LinearRegression()
new_model.fit(new_X_train, new_y_train)

new_predictions = new_model.predict(new_X_test)

print("\nOld Model Evaluation:")
old_mse = mean_squared_error(old_y_test, old_predictions)   
print(f"Mean Squared Error: {old_mse}")
old_r2 = r2_score(old_y_test, old_predictions)
print(f"R-squared: {old_r2}")



print("\nNew Model Evaluation:")
new_mse = mean_squared_error(new_y_test, new_predictions)
print(f"Mean Squared Error: {new_mse}")
new_r2 = r2_score(new_y_test, new_predictions)
print(f"R-squared: {new_r2}")