import pandas as pd
import joblib
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import(accuracy_score, classification_report, confusion_matrix)

trian_df=pd.read_csv(
    "backend/ml_training/dataset/train_emails.csv"
)
test_df=pd.read_csv(
    "backend/ml_training/dataset/test_emails.csv"
)
y_train=trian_df["Spam/Ham"]
y_test=test_df["Spam/Ham"]

x_train_tfidf=joblib.load(
    "backend/ml_training/models/X_train_tfidf.joblib"
)

X_test_tfidf=joblib.load(
    "backend/ml_training/models/X_test_tfidf.joblib"
)

model=MultinomialNB()

model.fit(x_train_tfidf,y_train)
print("MODEL TRAINING COMPLETED SUCCESSFULLY!")

y_pred=model.predict(X_test_tfidf)
print("\nPREDICTION COMPLETED!")

# Calculate accuracy

accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL ACCURACY:")
print(accuracy * 100, "%")


# Classification report

print("\nCLASSIFICATION REPORT:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Ham", "Spam"]
    )
)


# Confusion matrix

print("\nCONFUSION MATRIX:")

print(confusion_matrix(y_test, y_pred))

joblib.dump(
    model,
    "backend/ml_training/models/spam_classifier.joblib"
)

print("\nML model saved successfully!")