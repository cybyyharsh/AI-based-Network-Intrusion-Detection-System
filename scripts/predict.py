import joblib
import pandas as pd

MODEL_PATH = "models/random_forest.pkl"
SAMPLE_FILE = "cicids2017_cleaned.csv"

print("[*] Loading model...")
model = joblib.load(MODEL_PATH)

print("[*] Loading sample data...")
df = pd.read_csv(SAMPLE_FILE)

X_sample = df.drop("Label", axis=1).iloc[:5]

print("[*] Running predictions...")
predictions = model.predict(X_sample)

print("Predictions:", predictions)
