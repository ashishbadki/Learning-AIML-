
import joblib
import pandas as pd

from fastapi import FastAPI
from app.schemas import StudentInput, PredictionResponse


# 1. Create FastAPI application
app = FastAPI(
    title="Student Performance Predictor",
    description="API to predict student marks using ML",
    version="1.0.0"
)


# 2. Load saved model
model = joblib.load("model.joblib")


# 3. Home endpoint
@app.get("/")
def home():

    return {
        "message": "Student Performance Predictor API is running"
    }


# 4. Prediction endpoint
@app.post("/predict", response_model=PredictionResponse)
def predict_marks(student: StudentInput):

    # Convert input into DataFrame
    input_data = pd.DataFrame([{
        "study_hours": student.study_hours,
        "sleep_hours": student.sleep_hours
    }])

    # Generate prediction
    prediction = model.predict(input_data)

    # Return JSON response
    return {
        "predicted_marks": round(float(prediction[0]), 2),
        "message": "Prediction generated successfully"
    }
