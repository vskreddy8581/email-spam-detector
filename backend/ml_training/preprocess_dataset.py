
import pandas as pd
import re

# 1. Load original dataset
df = pd.read_csv(
    "backend/ml_training/dataset/enron_spam_data.csv",
    encoding="latin-1"
)

# 2. Check missing values before cleaning
print("Missing values before cleaning:")
print(df[["Subject", "Message"]].isnull().sum())

# 3. Replace missing subjects with empty strings
df["Subject"] = df["Subject"].fillna("")

# 4. Replace missing messages with empty strings
df["Message"] = df["Message"].fillna("")

# 5. Remove records where both subject and message are empty
df = df[
    (df["Subject"].str.strip() != "") |
    (df["Message"].str.strip() != "")
]

# 6. Check missing values after cleaning
print("\nMissing values after cleaning:")
print(df[["Subject", "Message"]].isnull().sum())

# 7. Display new dataset shape
print("\nDataset shape after cleaning:")
print(df.shape)

# 8. Save cleaned dataset
df.to_csv(
    "backend/ml_training/dataset/cleaned_emails.csv",
    index=False
)

print("\nCleaned dataset saved successfully!")


# Combine Subject and Message

df['email_text']=(df['Subject'].fillna('')+" "+df['Message'].fillna('')).str.strip()


print("\nCOMBINED EMAIL TEXT")

print(df[["email_text", "Spam/Ham"]].head(5))

print("\nMISSING EMAIL TEXT")

print(df["email_text"].isnull().sum())

df=df[['email_text','Spam/Ham']]

df.to_csv(
    "backend/ml_training/dataset/processed_emails.csv",index=False
)
print("\nProcessed dataset saved successfully!")



def clean_email(text):

    # Convert text to lowercase
    text = text.lower()

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Replace URLs with URL token
    text = re.sub(
        r"https?://\S+|www\.\S+",
        " URL ",
        text
    )

    # Remove unnecessary special characters
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text)

    return text.strip()



df["email_text"] = df["email_text"].apply(clean_email)

print("\nCLEANED EMAILS")

print(df[["email_text", "Spam/Ham"]].head(5))


df = df[["email_text", "Spam/Ham"]]

df.to_csv(
    "backend/ml_training/dataset/final_emails.csv",
    index=False
)

print("\nCleaned email dataset saved successfully!")