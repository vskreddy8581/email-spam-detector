import pandas as pd

from sklearn.model_selection import train_test_split

df = pd.read_csv(
    "backend/ml_training/dataset/labeled_emails.csv"
)


# Input features
X = df["email_text"]

# Target labels
y = df["Spam/Ham"]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("TOTAL DATASET:", len(df))

print("\nTRAINING DATA:", len(X_train))

print("\nTESTING DATA:", len(X_test))

print("\nTRAINING LABEL DISTRIBUTION")
print(y_train.value_counts())

print("\nTESTING LABEL DISTRIBUTION")
print(y_test.value_counts())

train_data=pd.DataFrame({
    "email_text":X_train,
    "Spam/Ham":y_train
})

test_data=pd.DataFrame({
    "email_text":X_test,
    "Spam/Ham":y_test
})

train_data.to_csv(
    "backend/ml_training/dataset/train_emails.csv",
    index=False
)

test_data.to_csv(
    "backend/ml_training/dataset/test_emails.csv",
    index=False
)

print("\nTraining and testing datasets saved successfully!")