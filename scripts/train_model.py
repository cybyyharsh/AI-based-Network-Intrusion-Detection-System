import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

DATA_FILE = "cicids2017_cleaned.csv"
MODEL_PATH = "models/random_forest.pkl"

print("[*] Loading dataset...")
df = pd.read_csv(DATA_FILE)

X = df.drop("Label", axis=1)
y = df["Label"]

print("[*] Splitting dataset...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("[*] Training Random Forest model...")
model = RandomForestClassifier(
    n_estimators=100,
    n_jobs=-1,
    random_state=42
)
model.fit(X_train, y_train)

print("[*] Evaluating model...")
preds = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, preds))
print(classification_report(y_test, preds))

os.makedirs("models", exist_ok=True)
joblib.dump(model, MODEL_PATH)

print(f"[✓] Model saved to {MODEL_PATH}")
