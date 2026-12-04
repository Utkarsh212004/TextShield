# TextShield: Fake News, Spam, Email & Image Threat Detector

TextShield checks whether text, emails, or screenshots look genuine or suspicious
(fake news, spam, or phishing). It uses NLP preprocessing, TF-IDF features,
Logistic Regression with per-word explainability, built-in Windows OCR for images,
and an interactive Streamlit dashboard.

## Run locally
pip install -r requirements.txt
python train.py         (trains on dataset.csv with columns text, label)
streamlit run app.py

## Files
app.py, analyzer.py, preprocess.py, train.py, predict.py, test_preprocess.py, ocr_helper.ps1

Note: results are statistical predictions, not verified facts.
