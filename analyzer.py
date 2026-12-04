"""analyzer.py - Explainable text, email phishing, and OCR image analysis for TextShield."""
import io
import os
import re
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from preprocess import clean

OCR_SCRIPT = Path(__file__).resolve().parent / "ocr_helper.ps1"

URGENCY_WORDS = {
    "urgent", "immediately", "asap", "today", "now", "suspended", "blocked",
    "verify", "expire", "expired", "final", "warning", "action", "limited",
}
CREDENTIAL_WORDS = {
    "password", "otp", "pin", "kyc", "bank", "account", "card", "billing",
    "login", "credentials", "pan", "ssn", "cvv",
}
REWARD_WORDS = {
    "won", "win", "winner", "free", "prize", "reward", "lottery", "cashback",
    "voucher", "gift", "claim", "congratulations", "selected",
}
BRAND_KEYWORDS = {
    "paypal", "amazon", "netflix", "microsoft", "hdfc", "sbi", "icici",
    "google", "apple", "paytm", "phonepe", "gpay",
}
FREE_EMAIL_PROVIDERS = {
    "gmail.com", "yahoo.com", "outlook.com", "hotmail.com", "rediffmail.com",
    "protonmail.com", "yandex.com", "mail.com",
}


def extract_text_signals(text):
    """Extract readable heuristic signals from raw text."""
    raw = str(text)
    urls = re.findall(r"(?:https?://|www\.)\S+", raw, flags=re.IGNORECASE)
    lower_tokens = set(re.findall(r"[a-z]+", raw.lower()))
    caps_words = [w for w in re.findall(r"\b[A-Z]{3,}\b", raw) if w not in {"SMS", "OTP", "URL", "MCA", "USD", "INR"}]
    exclamations = raw.count("!")
    money_mentions = re.findall(r"(?:\$|₹|rs\.?|rupees|usd|inr)\s*\d+|\d+\s*(?:rupees|usd|inr|kilos)", raw, flags=re.IGNORECASE)

    return {
        "urls": urls,
        "urgency_hits": sorted(lower_tokens & URGENCY_WORDS),
        "credential_hits": sorted(lower_tokens & CREDENTIAL_WORDS),
        "reward_hits": sorted(lower_tokens & REWARD_WORDS),
        "caps_words": caps_words,
        "exclamations": exclamations,
        "money_mentions": money_mentions,
        "word_count": len(raw.split()),
    }


def predict_with_explainability(text, model, vectorizer, top_k=8):
    """Classify text and compute per-word TF-IDF * weight contributions."""
    cleaned = clean(text)
    vec = vectorizer.transform([cleaned])
    pred = int(model.predict(vec)[0])
    probs = model.predict_proba(vec)[0]
    prob_genuine = float(probs[0] * 100.0)
    prob_suspicious = float(probs[1] * 100.0)
    confidence = prob_suspicious if pred == 1 else prob_genuine

    feature_names = vectorizer.get_feature_names_out()
    coef = model.coef_[0]

    # Compute exact contribution of each active TF-IDF stem in this input
    row_coo = vec.tocoo()
    contributions = []
    for col_idx, tfidf_val in zip(row_coo.col, row_coo.data):
        score = float(tfidf_val * coef[col_idx])
        contributions.append((str(feature_names[col_idx]), score))

    suspicious_drivers = sorted(
        [(w, s) for w, s in contributions if s > 0],
        key=lambda x: x[1],
        reverse=True,
    )[:top_k]
    genuine_drivers = sorted(
        [(w, abs(s)) for w, s in contributions if s < 0],
        key=lambda x: x[1],
        reverse=True,
    )[:top_k]

    return {
        "cleaned": cleaned,
        "cleaned_word_count": len(cleaned.split()),
        "pred": pred,
        "label": "Suspicious" if pred == 1 else "Genuine",
        "confidence": round(confidence, 1),
        "prob_suspicious": round(prob_suspicious, 1),
        "prob_genuine": round(prob_genuine, 1),
        "suspicious_drivers": suspicious_drivers,
        "genuine_drivers": genuine_drivers,
        "signals": extract_text_signals(text),
    }


def analyze_email(sender, subject, body, model, vectorizer):
    """Run combined ML + email-specific phishing/spam header and body audit."""
    combined_text = f"Subject: {subject.strip()}. {body.strip()}".strip()
    ml_result = predict_with_explainability(combined_text, model, vectorizer)

    flags = []
    risk_bonus = 0
    sender_flagged = False

    sender_clean = sender.strip().lower()
    if sender_clean:
        if "@" not in sender_clean or "." not in sender_clean.split("@")[-1]:
            flags.append("Invalid or malformed sender email format.")
            risk_bonus += 15
            sender_flagged = True
        else:
            local_part, domain = sender_clean.split("@", 1)
            if any(ch.isdigit() for ch in domain) and any(b in domain for b in BRAND_KEYWORDS):
                flags.append(f"Possible lookalike/spoofed domain detected: '{domain}'.")
                risk_bonus += 25
                sender_flagged = True
            if domain in FREE_EMAIL_PROVIDERS and any(
                b in (subject + " " + body).lower() for b in BRAND_KEYWORDS
            ):
                flags.append(
                    f"Brand/bank claim sent from free webmail provider ('{domain}')."
                )
                risk_bonus += 20
                sender_flagged = True
            if any(tag in domain for tag in ("verify", "secure-", "login-", "support-", "claim", "refund")):
                flags.append(f"Suspicious action-oriented sender domain: '{domain}'.")
                risk_bonus += 20
                sender_flagged = True
            if not sender_flagged:
                flags.append(f"Sender domain '{domain}' shows no obvious spoofing pattern.")

    subject_signals = extract_text_signals(subject)
    if subject_signals["urgency_hits"] or subject_signals["reward_hits"]:
        hits = subject_signals["urgency_hits"] + subject_signals["reward_hits"]
        flags.append("Urgency/bait keywords in subject: " + ", ".join(hits[:5]) + ".")
        risk_bonus += 12

    body_signals = ml_result["signals"]
    if body_signals["urls"] and body_signals["credential_hits"]:
        flags.append("Contains external link(s) alongside credential/account keywords.")
        risk_bonus += 20
    elif body_signals["urls"]:
        flags.append(f"Contains {len(body_signals['urls'])} external link(s) — verify domain before clicking.")
        risk_bonus += 8

    if body_signals["money_mentions"]:
        flags.append("Mentions monetary amounts/prizes: " + ", ".join(body_signals["money_mentions"][:3]) + ".")
        risk_bonus += 8

    combined_risk = min(100.0, round(0.75 * ml_result["prob_suspicious"] + 0.25 * min(100.0, risk_bonus * 1.6), 1))
    is_phishing = ml_result["pred"] == 1 or combined_risk >= 55.0

    return {
        "ml": ml_result,
        "sender": sender.strip(),
        "subject": subject.strip(),
        "flags": flags,
        "combined_risk": combined_risk,
        "is_suspicious": is_phishing,
        "sender_suspicious": sender_flagged,
        "subject_suspicious": bool(subject_signals["urgency_hits"] or subject_signals["reward_hits"]),
        "links_found": body_signals["urls"],
    }


def extract_text_from_image(image_bytes):
    """Extract text from an uploaded image using Pillow + Windows built-in OCR."""
    image = Image.open(io.BytesIO(image_bytes))
    info = {
        "format": image.format or "Unknown",
        "width": image.width,
        "height": image.height,
        "mode": image.mode,
    }

    # Upscale small images so OCR recognizes text crisply
    rgb_img = image.convert("RGB")
    if rgb_img.width < 900:
        scale = max(2, int(900 / max(1, rgb_img.width)))
        rgb_img = rgb_img.resize(
            (rgb_img.width * scale, rgb_img.height * scale),
            Image.Resampling.LANCZOS,
        )

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = tmp.name
        rgb_img.save(tmp_path, format="PNG")

        if OCR_SCRIPT.exists() and os.name == "nt":
            proc = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(OCR_SCRIPT),
                    "-ImagePath",
                    tmp_path,
                ],
                capture_output=True,
                text=True,
                timeout=20,
            )
            if proc.returncode == 0:
                return proc.stdout.strip(), info, None
            return "", info, proc.stderr.strip() or "Windows OCR returned an error."

        # Fallback for Linux / Streamlit Cloud if pytesseract + tesseract-ocr are available
        try:
            import pytesseract
            extracted = pytesseract.image_to_string(rgb_img).strip()
            return extracted, info, None
        except Exception as exc:
            return "", info, f"OCR unavailable on this environment: {exc}"
    except Exception as exc:
        return "", info, str(exc)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def create_demo_image(kind):
    """Generate a realistic PNG screenshot bytes buffer for 1-click demo."""
    presets = {
        "spam_sms": (
            "SMS Alert • Unknown Sender",
            [
                "Congratulations! You have won a free iPhone 16.",
                "Click http://claim-851.com now to claim your reward.",
                "Offer expires today. Reply YES immediately!",
            ],
            "#FFF5F5",
            "#B91C1C",
        ),
        "fake_news": (
            "Breaking Viral Post",
            [
                "BREAKING: Scientists confirm drinking hot water",
                "cures all diseases overnight! Doctors hide the",
                "truth from mainstream media. Share before deleted!",
            ],
            "#FEF2F2",
            "#991B1B",
        ),
        "genuine_news": (
            "City News Bulletin",
            [
                "The state government announced new rules for",
                "public transport on Monday, officials said.",
                "The timetable will be published on the portal.",
            ],
            "#F0FDF4",
            "#166534",
        ),
    }
    title, lines, bg_color, accent_color = presets.get(kind, presets["spam_sms"])
    img = Image.new("RGB", (920, 360), bg_color)
    draw = ImageDraw.Draw(img)

    # Top header bar
    draw.rectangle([(0, 0), (920, 64)], fill=accent_color)
    try:
        title_font = ImageFont.truetype("arialbd.ttf", 26)
        body_font = ImageFont.truetype("arial.ttf", 28)
    except OSError:
        title_font = ImageFont.load_default()
        body_font = ImageFont.load_default()

    draw.text((32, 18), title, fill="#FFFFFF", font=title_font)
    y = 105
    for line in lines:
        draw.text((36, y), line, fill="#111827", font=body_font)
        y += 58

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def get_top_model_words(model, vectorizer, top_n=12):
    """Return top suspicious and genuine stems with their logistic regression weights."""
    words = vectorizer.get_feature_names_out()
    weights = model.coef_[0]
    order = weights.argsort()
    top_genuine = [(str(words[i]), round(float(weights[i]), 3)) for i in order[:top_n]]
    top_suspicious = [(str(words[i]), round(float(weights[i]), 3)) for i in order[-top_n:][::-1]]
    return top_suspicious, top_genuine
