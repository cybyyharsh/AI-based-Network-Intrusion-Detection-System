import pandas as pd

INPUT_FILE = "cicids2017_full.csv"
OUTPUT_FILE = "cicids2017_cleaned.csv"

print("[*] Loading dataset...")
df = pd.read_csv(INPUT_FILE, low_memory=False)

# Strip column names
df.columns = df.columns.str.strip()

# Drop duplicate rows
df.drop_duplicates(inplace=True)

# Replace infinite values
df.replace([float("inf"), float("-inf")], pd.NA, inplace=True)

# Drop rows with missing values
df.dropna(inplace=True)

# Encode labels
df["Label"] = df["Label"].astype("category").cat.codes

print("[*] Saving cleaned dataset...")
df.to_csv(OUTPUT_FILE, index=False)

print("[✓] Preprocessing completed successfully")
