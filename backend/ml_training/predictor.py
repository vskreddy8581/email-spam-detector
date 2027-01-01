
import joblib
from pathlib import Path


# Get current directory
BASE_DIR = Path(__file__).resolve().parent

# Model file paths
VECTORIZER_PATH = BASE_DIR / "models" / "tfidf_vectorizer.joblib"

MODEL_PATH = BASE_DIR / "models" / "spam_classifier.joblib"


# Load trained models
tfidf = joblib.load(VECTORIZER_PATH)

model = joblib.load(MODEL_PATH)


def predict_email(email):

    # Validate input
    if not isinstance(email, str) or not email.strip():
        raise ValueError("Email text cannot be empty")

    # Convert email into numerical features
    email_vector = tfidf.transform([email])

    # Predict category
    prediction = model.predict(email_vector)[0]

    # Get spam probability
    probabilities = model.predict_proba(email_vector)[0]

    spam_index = list(model.classes_).index(1)

    spam_probability = probabilities[spam_index] * 100

    # Convert prediction into readable result
    result = "SPAM" if prediction == 1 else "HAM"

    # Return prediction details
    return {
        "email": email,
        "prediction": result,
        "spam_probability": round(float(spam_probability), 2)
    }
