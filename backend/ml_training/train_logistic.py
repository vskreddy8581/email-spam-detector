import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import(accuracy_score, classification_report, confusion_matrix)

train_df = pd.read_csv(
    "backend/ml_training/dataset/train_emails.csv"
)

test_df = pd.read_csv(
    "backend/ml_training/dataset/test_emails.csv"
)

y_train = train_df["Spam/Ham"]
y_test = test_df["Spam/Ham"]

x_train_tfidf = joblib.load(
    "backend/ml_training/models/X_train_tfidf.joblib"
)
x_test_tfidf = joblib.load(
    "backend/ml_training/models/X_test_tfidf.joblib"
)

model = LogisticRegression(max_iter=1000,C=1.0)

model.fit(x_train_tfidf, y_train)
print("\nLogistic Regression Model Training Completed Successfully!")

y_pred = model.predict(x_test_tfidf)
print("\nPredictions Completed!")

accuracy = accuracy_score(y_test, y_pred)

print("\nLOGISTIC REGRESSION ACCURACY:")
print(accuracy * 100, "%")

print("\nCLASSIFICATION REPORT:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Ham", "Spam"]
    )
)

print("\nCONFUSION MATRIX:")

print(confusion_matrix(y_test, y_pred))

import pandas as pd

df = pd.read_csv(
    "backend/ml_training/dataset/train_emails.csv"
)

print("\nLABEL DISTRIBUTION:")
print(df["Spam/Ham"].value_counts())

print("\nSAMPLE HAM EMAILS:")
print(
    df[df["Spam/Ham"] == 0]["email_text"]
    .head(5)
    .to_string(index=False)
)

print("\nSAMPLE SPAM EMAILS:")
print(
    df[df["Spam/Ham"] == 1]["email_text"]
    .head(5)
    .to_string(index=False)
)