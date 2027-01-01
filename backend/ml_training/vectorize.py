import os
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer

# Create models directory if it doesn't exist
os.makedirs("backend/ml_training/models", exist_ok=True)

train_df=pd.read_csv(
    "backend/ml_training/dataset/train_emails.csv"
)

test_df=pd.read_csv(
    "backend/ml_training/dataset/test_emails.csv"
)


# Separate email text

X_train = train_df["email_text"].fillna("").astype(str)
X_test = test_df["email_text"].fillna("").astype(str)

# Check missing values

print("Missing values in training data:",
      X_train.isnull().sum())

print("Missing values in testing data:",
      X_test.isnull().sum())


tfidf=TfidfVectorizer(
    max_features=20000,
    ngram_range=(1,2),
    min_df=2,
    sublinear_tf=True
)
X_train_tfidf=tfidf.fit_transform(X_train)
X_test_tfidf=tfidf.transform(X_test)

print("TF-IDF VECTORIZATION COMPLETED")

print("\nTraining matrix shape:")
print(X_train_tfidf.shape)

print("\nTesting matrix shape:")
print(X_test_tfidf.shape)

print("\nTotal vocabulary size:")
print(len(tfidf.vocabulary_))

print("\nSample vocabulary:")
print(list(tfidf.vocabulary_.keys())[:20])


joblib.dump(
    tfidf,
    "backend/ml_training/models/tfidf_vectorizer.joblib"
)

joblib.dump(
    X_train_tfidf,
    "backend/ml_training/models/X_train_tfidf.joblib"
)
joblib.dump(
    X_test_tfidf,
    "backend/ml_training/models/X_test_tfidf.joblib"
)


print("\nTF-IDF files saved successfully!")