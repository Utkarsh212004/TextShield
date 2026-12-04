"""predict.py - check one text from the command line.
Usage: python predict.py "your text here"
"""
import sys
import joblib
from preprocess import clean

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

if len(sys.argv) < 2:
    print("Usage: python predict.py \"your text here\"")
    sys.exit(1)

text = sys.argv[1]
vec = vectorizer.transform([clean(text)])
pred = model.predict(vec)[0]
prob = model.predict_proba(vec)[0][pred] * 100

label = "Suspicious (fake news or spam)" if pred == 1 else "Genuine"
print(label + " - confidence " + str(round(prob, 1)) + "%")
