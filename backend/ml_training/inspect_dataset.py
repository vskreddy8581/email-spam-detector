
import pandas as pd

# Step 1: Load dataset
df = pd.read_csv(
    "backend/ml_training/dataset/enron_spam_data.csv",
    encoding="latin-1"
)

# Step 2: Display first five records
print("\nFIRST FIVE EMAILS")
print(df.head())

# Step 3: Dataset shape
print("\nDATASET SHAPE")
print(df.shape)

# Step 4: Column names
print("\nCOLUMN NAMES")
print(df.columns.tolist())

# Step 5: Dataset information
print("\nDATASET INFORMATION")
df.info()

# Step 6: Missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# Step 7: Dataset summary
print("\nDATASET SUMMARY")
print(df.describe(include="all"))


print("\nSpam and ham counts")
print(df['Spam/Ham'].value_counts())

print("\nSPAM AND HAM PERCENTAGE")

print(
    df["Spam/Ham"].value_counts(normalize=True) * 100
)

print("\nSAMPLE SPAM EMAILS")

print(
    df[df["Spam/Ham"] == "spam"][["Subject", "Message"]].head(3)
)

print("\nSAMPLE HAM EMAILS")

print(
    df[df["Spam/Ham"] == "ham"][["Subject", "Message"]].head(3)
)