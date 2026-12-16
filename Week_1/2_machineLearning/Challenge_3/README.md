# Student Performance Prediction API

A Machine Learning-powered REST API that predicts student academic performance based on daily study hours and sleep hours.

This project combines **Machine Learning, Python Backend Development, FastAPI, Pydantic, and Model Serialization** to build an end-to-end prediction service.

## Project Overview

The Student Performance Prediction API uses a trained Linear Regression model to estimate a student's marks based on two input features:

- Study Hours
- Sleep Hours

The trained model is saved using Joblib and loaded by FastAPI to generate predictions without retraining the model for every request.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Dataset handling |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning |
| Linear Regression | Prediction algorithm |
| Joblib | Model serialization |
| FastAPI | REST API development |
| Pydantic | Input validation |
| Uvicorn | ASGI server |
| JSON | API request and response format |

## Project Structure

```text
Challenge_3_Prediction_API/
│
├── dataset.csv
├── model.joblib
├── train_model.py
├── requirements.txt
│
└── app/
    ├── __init__.py
    ├── main.py
    └── schemas.py
```

## Dataset

The project uses a synthetic dataset containing 500 student records.

| Feature | Description |
|---|---|
| study_hours | Daily study hours |
| sleep_hours | Daily sleep hours |
| marks | Student academic marks (0–100) |

The dataset is used to train the Linear Regression model.

## Installation and Setup

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd Challenge_3_Prediction_API
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

## Model Training

Run the training script:

```bash
python train_model.py
```

This script:

1. Loads the student dataset.
2. Selects study hours and sleep hours as features.
3. Selects marks as the target variable.
4. Trains a Linear Regression model.
5. Saves the trained model as `model.joblib`.

## Start the FastAPI Server

Run:

```bash
python -m uvicorn app.main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Check API status |
| POST | `/predict` | Predict student marks |

## Prediction API

### Endpoint

```http
POST /predict
```

### Request Body

```json
{
    "study_hours": 6,
    "sleep_hours": 8
}
```

### Example Response

```json
{
    "predicted_marks": 75.42,
    "message": "Prediction generated successfully"
}
```

*The response above is illustrative. Actual predictions depend on the trained model.*

## Input Validation

Pydantic validates incoming request data.

Validation rules:

- Study hours must be between 0 and 24.
- Sleep hours must be between 0 and 24.
- Both fields are required.
- Additional unexpected fields are rejected.

Invalid input results in an HTTP `422 Unprocessable Entity` response.

## Interactive API Documentation

FastAPI automatically generates interactive Swagger documentation.

Open:

```text
http://127.0.0.1:8000/docs
```

You can test the `/predict` endpoint directly through the browser.

## Key Learning Outcomes

Through this project, I learned:

- Training Machine Learning models using Scikit-learn.
- Saving and loading trained models using Joblib.
- Building REST APIs using FastAPI.
- Validating request data using Pydantic.
- Handling JSON requests and responses.
- Integrating Machine Learning models with Python backend applications.
- Generating predictions through API endpoints.

## Future Improvements

- Add more student performance features.
- Compare multiple Machine Learning algorithms.
- Implement model evaluation and cross-validation.
- Add automated API testing using Pytest.
- Implement logging and exception handling.
- Connect the API with a React frontend.
- Deploy the API using Docker and a cloud platform.

## Author

**Ashish Badki**

Electronics and Telecommunication Engineering Student | Aspiring AI/ML Engineer

- GitHub: https://github.com/ashishbadki
- LeetCode: https://leetcode.com/u/ashishbadki03/

---

**Project Category:** Machine Learning + Backend Engineering

**Difficulty:** Advanced Beginner

**Status:** Learning Project