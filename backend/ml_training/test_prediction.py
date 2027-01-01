
from predictor import predict_email


# Custom emails
emails = [

    "Congratulations! You won a lucky draw. Claim your free prize now!",

    "Hello, please attend the project meeting tomorrow at 10 AM.",

    "You have won a free gift. Click here to claim your reward."

]


# Test predictions
for email in emails:

    result = predict_email(email)

    print("\nEMAIL:", result["email"])

    print("PREDICTION:", result["prediction"])

    print(
        "SPAM PROBABILITY:",
        result["spam_probability"],
        "%"
    )
