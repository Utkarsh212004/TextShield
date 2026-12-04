"""train.py - train the TextShield model and save it."""
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from preprocess import clean

DATA_FILE = "dataset.csv"       # columns: text, label (0 = genuine, 1 = fake/spam)
MODEL_FILE = "model.pkl"
VECTORIZER_FILE = "vectorizer.pkl"
METRICS_FILE = "model_metrics.json"

# ---- 1. Load data ------------------------------------------------
data = pd.read_csv(DATA_FILE)
data = data[["text", "label"]]
data = data.dropna()                            # remove empty rows
data = data.drop_duplicates()                   # remove repeated texts
print("Rows after cleaning:", len(data))
print(data["label"].value_counts())

# ---- 2. Preprocess text -----------------------------------------
data["clean_text"] = data["text"].apply(clean)
data = data[data["clean_text"].str.strip() != ""]

# ---- 3. Split into training and test sets -----------------------
x_train, x_test, y_train, y_test = train_test_split(
    data["clean_text"],
    data["label"],
    test_size=0.2,
    random_state=42,
    stratify=data["label"],     # keep class ratio equal in both parts
)

# ---- 4. TF-IDF features -----------------------------------------
vectorizer = TfidfVectorizer(max_features=5000)
x_train_vec = vectorizer.fit_transform(x_train)  # learn vocabulary on train only
x_test_vec = vectorizer.transform(x_test)

# ---- 5. Train Logistic Regression -------------------------------
model = LogisticRegression(max_iter=1000)
model.fit(x_train_vec, y_train)

# ---- 6. Evaluate -------------------------------------------------
y_pred = model.predict(x_test_vec)
acc = round(float(accuracy_score(y_test, y_pred)), 4)
cm = confusion_matrix(y_test, y_pred)
precision, recall, f1, support = precision_recall_fscore_support(
    y_test, y_pred, average=None, labels=[0, 1]
)

print("\nAccuracy:", acc)
print("\nClassification report:")
print(classification_report(y_test, y_pred,
                            target_names=["genuine", "suspicious"]))
print("Confusion matrix:")
print(cm)

# ---- 7. Save -----------------------------------------------------
joblib.dump(model, MODEL_FILE)
joblib.dump(vectorizer, VECTORIZER_FILE)

metrics = {
    "total_rows": int(len(data)),
    "train_rows": int(len(x_train)),
    "test_rows": int(len(x_test)),
    "genuine_count": int((data["label"] == 0).sum()),
    "suspicious_count": int((data["label"] == 1).sum()),
    "vocab_size": int(len(vectorizer.get_feature_names_out())),
    "accuracy": acc,
    "precision_genuine": round(float(precision[0]), 4),
    "recall_genuine": round(float(recall[0]), 4),
    "f1_genuine": round(float(f1[0]), 4),
    "precision_suspicious": round(float(precision[1]), 4),
    "recall_suspicious": round(float(recall[1]), 4),
    "f1_suspicious": round(float(f1[1]), 4),
    "confusion_matrix": cm.tolist(),
}
with open(METRICS_FILE, "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)

print("\nSaved", MODEL_FILE, ",", VECTORIZER_FILE, "and", METRICS_FILE)
