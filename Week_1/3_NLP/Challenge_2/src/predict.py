
import joblib

from pathlib import Path


# =====================================
# 1. MODEL PATH
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "sentiment_model.pkl"


# =====================================
# 2. LOAD TRAINED MODEL
# =====================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "Trained model not found. Run train.py first."
    )

model = joblib.load(MODEL_PATH)

print("Sentiment model loaded successfully!")


# =====================================
# 3. PREDICTION FUNCTION
# =====================================

def predict_sentiment(review: str):

    if not review.strip():
        raise ValueError("Review cannot be empty.")

    prediction = model.predict([review])[0]

    probabilities = model.predict_proba([review])[0]

    class_probabilities = {
        label: round(float(probability), 3)
        for label, probability in zip(
            model.classes_,
            probabilities
        )
    }

    return prediction, class_probabilities


# =====================================
# 4. TEST CUSTOM REVIEWS
# =====================================

new_reviews = [
    "This product is absolutely amazing",
    "Worst purchase of my life",
    "I am very happy with this phone",
    "The quality is super disgusting"
]


print("\nCUSTOM PREDICTIONS")

for review in new_reviews:

    prediction, probabilities = predict_sentiment(review)

    print(f"\nReview: {review}")
    print(f"Sentiment: {prediction}")
    print(f"Class probabilities: {probabilities}")


# =====================================
# 5. INTERACTIVE PREDICTION
# =====================================

while True:

    review = input("\nEnter a customer review (or type 'exit'): ")

    if review.lower() == "exit":
        print("Exiting Sentiment Analyzer...")
        break

    try:
        prediction, probabilities = predict_sentiment(review)

        print("\nPredicted Sentiment:", prediction)
        print("Class probabilities:", probabilities)

    except ValueError as error:
        print("Error:", error)
