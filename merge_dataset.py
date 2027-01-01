import pandas as pd
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "backend/ml_training/dataset"

TRAIN_PATH = DATASET_DIR / "train_emails.csv"
SUPPLEMENT_PATH = DATASET_DIR / "transactional_email_supplement.csv"
BACKUP_PATH = DATASET_DIR / "train_emails_backup.csv"

# Load datasets
train_df = pd.read_csv(TRAIN_PATH)
supplement_df = pd.read_csv(SUPPLEMENT_PATH)

# Validate columns
required = {"email_text", "Spam/Ham"}

if not required.issubset(train_df.columns):
    raise ValueError("Training dataset columns are incorrect.")

if not required.issubset(supplement_df.columns):
    raise ValueError("Supplement dataset columns are incorrect.")

# Combine datasets
combined_df = pd.concat(
    [train_df, supplement_df],
    ignore_index=True,
    sort=False
)

combined_df["email_text"] = (
    combined_df["email_text"].fillna("").astype(str)
)

combined_df["Spam/Ham"] = pd.to_numeric(
    combined_df["Spam/Ham"], errors="raise"
).astype(int)

if not set(combined_df["Spam/Ham"].unique()).issubset({0, 1}):
    raise ValueError("Labels must be 0 (HAM) or 1 (SPAM).")

# Normalize text to identify duplicates
combined_df["_normalized"] = (
    combined_df["email_text"]
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

# Check for conflicting labels
conflicts = (
    combined_df.groupby("_normalized")["Spam/Ham"].nunique()
)

if (conflicts > 1).any():
    raise ValueError(
        "Some identical emails have conflicting labels. "
        "Inspect these rows before merging."
    )

# Remove duplicate emails
combined_df.drop_duplicates(
    subset=["_normalized", "Spam/Ham"],
    inplace=True
)

combined_df.drop(columns=["_normalized"], inplace=True)

# Keep original training dataset as backup
if not BACKUP_PATH.exists():
    shutil.copy2(TRAIN_PATH, BACKUP_PATH)

# Save merged dataset
combined_df.to_csv(TRAIN_PATH, index=False)

print("DATASET MERGED SUCCESSFULLY!")
print("\nUpdated dataset distribution:")
print(combined_df["Spam/Ham"].value_counts())

print("\nTotal emails:", len(combined_df))