"""test_textshield.py - Comprehensive 18-case test suite covering preprocessing,
ML classification, explainability, email phishing detection, Windows OCR image
prediction, CLI prediction, and Streamlit UI interactions.
Run: python -m unittest -v test_textshield
"""
import subprocess
import sys
import time
import unittest

import joblib
from streamlit.testing.v1 import AppTest

from analyzer import (
    analyze_email,
    create_demo_image,
    extract_text_from_image,
    get_top_model_words,
    predict_with_explainability,
)
from preprocess import clean


class TestTextShieldEndToEnd(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.model = joblib.load("model.pkl")
        cls.vectorizer = joblib.load("vectorizer.pkl")

    # 1-3: Preprocessing tests
    def test_01_clean_lowercase_and_punctuation(self):
        self.assertEqual(clean("WIN!!! FREE???"), "win free")

    def test_02_clean_links_digits_stopwords_stemming(self):
        cleaned = clean("Congratulations! Claim 50000 at http://claim-now.com immediately")
        self.assertNotIn("http", cleaned)
        self.assertNotIn("50000", cleaned)
        self.assertIn("congratul", cleaned)
        self.assertIn("immedi", cleaned)

    def test_03_clean_empty_and_none_safety(self):
        self.assertEqual(clean("   "), "")
        self.assertEqual(clean(None), "none")

    # 4-9: News, SMS, Explainability & Edge Cases
    def test_04_spam_sms_and_explainability(self):
        res = predict_with_explainability(
            "Congratulations! You have won a free iPhone. Click http://claim-999.com now to claim your reward.",
            self.model,
            self.vectorizer,
        )
        self.assertEqual(res["pred"], 1)
        self.assertGreater(res["confidence"], 80.0)
        self.assertTrue(len(res["suspicious_drivers"]) > 0)
        self.assertEqual(len(res["signals"]["urls"]), 1)

    def test_05_fake_news_detection(self):
        res = predict_with_explainability(
            "Breaking: scientists confirm drinking hot water cures cancer, doctors hide the truth from media.",
            self.model,
            self.vectorizer,
        )
        self.assertEqual(res["pred"], 1)
        self.assertGreater(res["prob_suspicious"], 70.0)

    def test_06_genuine_news_detection(self):
        res = predict_with_explainability(
            "The state government announced new rules for public transport on Monday, officials said.",
            self.model,
            self.vectorizer,
        )
        self.assertEqual(res["pred"], 0)
        self.assertGreater(res["prob_genuine"], 75.0)
        self.assertTrue(len(res["genuine_drivers"]) > 0)

    def test_07_normal_personal_message(self):
        res = predict_with_explainability(
            "Hi, the AI class has been moved to 4 pm tomorrow. Please bring the project report.",
            self.model,
            self.vectorizer,
        )
        self.assertEqual(res["pred"], 0)

    def test_08_long_article_performance(self):
        long_text = " ".join(
            ["The city council approved the budget for road repairs after a long discussion."] * 500
        )
        start = time.perf_counter()
        res = predict_with_explainability(long_text, self.model, self.vectorizer)
        elapsed = time.perf_counter() - start
        self.assertEqual(res["pred"], 0)
        self.assertLess(elapsed, 2.0)

    def test_09_emojis_symbols_and_non_english_safety(self):
        res_emoji = predict_with_explainability("🎁🔥 FREE PRIZE!!! 💰💰 Click http://win-100.com", self.model, self.vectorizer)
        self.assertIn(res_emoji["pred"], (0, 1))
        res_hindi = predict_with_explainability("यह एक हिंदी संदेश है", self.model, self.vectorizer)
        self.assertIn(res_hindi["pred"], (0, 1))
        self.assertEqual(res_hindi["cleaned"], "")

    # 10-13: Email Phishing & Spam Detector
    def test_10_email_spoofed_bank_phishing(self):
        res = analyze_email(
            "security@hdfc-verify88.gmail.com",
            "URGENT: Your HDFC Bank account has been suspended",
            "Verify your password and OTP immediately at http://auth-check-412.com within 24 hours.",
            self.model,
            self.vectorizer,
        )
        self.assertTrue(res["is_suspicious"])
        self.assertTrue(res["sender_suspicious"])
        self.assertTrue(res["subject_suspicious"])
        self.assertGreater(res["combined_risk"], 75.0)

    def test_11_email_free_webmail_brand_impersonation(self):
        res = analyze_email(
            "support.billing@gmail.com",
            "Action Required: PayPal Billing Issue",
            "Click http://secure-login-222.com to confirm your card details today.",
            self.model,
            self.vectorizer,
        )
        self.assertTrue(res["is_suspicious"])
        self.assertTrue(any("free webmail" in f.lower() for f in res["flags"]))

    def test_12_email_lottery_scam(self):
        res = analyze_email(
            "rewards@claim-global.com",
            "Congratulations! You won 50000 USD",
            "Reply with your bank account number and phone details to claim your free prize.",
            self.model,
            self.vectorizer,
        )
        self.assertTrue(res["is_suspicious"])

    def test_13_email_genuine_university_notice(self):
        res = analyze_email(
            "coordinator@jecrcu.edu.in",
            "MCA Major Project Review Schedule",
            "Dear students, please submit your project report before Friday at 11 am in the computer lab.",
            self.model,
            self.vectorizer,
        )
        self.assertFalse(res["is_suspicious"])
        self.assertFalse(res["sender_suspicious"])
        self.assertLess(res["combined_risk"], 35.0)

    # 14-16: Image OCR Prediction Roundtrips
    def test_14_image_ocr_spam_sms(self):
        txt, info, err = extract_text_from_image(create_demo_image("spam_sms"))
        self.assertIsNone(err)
        self.assertIn("iPhone", txt)
        res = predict_with_explainability(txt, self.model, self.vectorizer)
        self.assertEqual(res["pred"], 1)

    def test_15_image_ocr_fake_news(self):
        txt, info, err = extract_text_from_image(create_demo_image("fake_news"))
        self.assertIsNone(err)
        self.assertIn("Scientists", txt)
        res = predict_with_explainability(txt, self.model, self.vectorizer)
        self.assertEqual(res["pred"], 1)

    def test_16_image_ocr_genuine_news(self):
        txt, info, err = extract_text_from_image(create_demo_image("genuine_news"))
        self.assertIsNone(err)
        self.assertIn("government", txt.lower())
        res = predict_with_explainability(txt, self.model, self.vectorizer)
        self.assertEqual(res["pred"], 0)

    # 17: CLI predict.py & top global weights
    def test_17_cli_predict_and_top_words(self):
        out_spam = subprocess.check_output(
            [sys.executable, "predict.py", "Congratulations! You won a free prize."],
            text=True,
        )
        self.assertIn("Suspicious", out_spam)
        out_gen = subprocess.check_output(
            [sys.executable, "predict.py", "The university will publish semester results on Friday."],
            text=True,
        )
        self.assertIn("Genuine", out_gen)
        susp, gen = get_top_model_words(self.model, self.vectorizer, top_n=10)
        self.assertEqual(len(susp), 10)
        self.assertEqual(len(gen), 10)

    # 18: End-to-End Streamlit AppTest
    def test_18_streamlit_ui_all_tabs(self):
        at = AppTest.from_file("app.py").run(timeout=25)
        self.assertFalse(at.exception)
        self.assertEqual(len(at.tabs), 4)

        # Empty check warning
        at.button[4].click().run(timeout=15)
        self.assertTrue(len(at.warning) >= 1)

        # News/SMS sample & analyze
        at.button[0].click().run(timeout=15)
        at.button[4].click().run(timeout=15)
        self.assertFalse(at.exception)

        # Email phishing preset & scan
        at.button[6].click().run(timeout=15)
        at.button[9].click().run(timeout=15)
        self.assertFalse(at.exception)

        # Image OCR demo
        at.button[10].click().run(timeout=25)
        self.assertFalse(at.exception)

        # Batch scan
        at.button[13].click().run(timeout=15)
        self.assertFalse(at.exception)
        self.assertEqual(len(at.dataframe), 1)


if __name__ == "__main__":
    unittest.main()
