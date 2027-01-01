
import pandas as pd

# Step 1: Load cleaned dataset
df = pd.read_csv(
    "backend/ml_training/dataset/final_emails.csv"
)

# Step 2: Display original labels
print("ORIGINAL LABELS")
print(df["Spam/Ham"].value_counts())

# Step 3: Convert text labels into numbers
df["Spam/Ham"] = df["Spam/Ham"].map({
    "ham": 0,
    "spam": 1
})

# Step 4: Check for invalid labels
print("\nMISSING LABELS AFTER ENCODING")
print(df["Spam/Ham"].isnull().sum())

# Step 5: Display encoded labels
print("\nENCODED LABELS")
print(df["Spam/Ham"].value_counts())

# Step 6: Save the encoded dataset
df.to_csv(
    "backend/ml_training/dataset/labeled_emails.csv",
    index=False
)

print("\nLabeled dataset saved successfully!")
