from flask import Flask, request, render_template_string
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download('stopwords', quiet=True)

app = Flask(__name__)

# Load model and vectorizer
model  = joblib.load('fake_job_model.pkl')
tfidf  = joblib.load('tfidf_vectorizer.pkl')

stemmer    = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    if not isinstance(text, str):
        return ''
    text = re.sub(r'<.*?>', ' ', text)
    text = text.lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    tokens = text.split()
    tokens = [stemmer.stem(w) for w in tokens if w not in stop_words and len(w) > 2]
    return ' '.join(tokens)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Fake Job Detector</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            font-family: 'Segoe UI', sans-serif;
            background: #0f0f1a;
            color: #e0e0e0;
            min-height: 100vh;
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 20px;
        }
        .container {
            background: #1a1a2e;
            border: 1px solid #2a2a4a;
            border-radius: 16px;
            padding: 40px;
            max-width: 680px;
            width: 100%;
            box-shadow: 0 0 40px rgba(100,100,255,0.1);
        }
        h1 {
            font-size: 1.8rem;
            color: #a78bfa;
            margin-bottom: 8px;
        }
        .subtitle {
            color: #888;
            margin-bottom: 30px;
            font-size: 0.9rem;
        }
        label {
            display: block;
            font-size: 0.85rem;
            color: #aaa;
            margin-bottom: 8px;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        textarea {
            width: 100%;
            height: 180px;
            background: #0f0f1a;
            border: 1px solid #333;
            border-radius: 10px;
            color: #e0e0e0;
            font-size: 0.95rem;
            padding: 14px;
            resize: vertical;
            outline: none;
            transition: border-color 0.2s;
        }
        textarea:focus { border-color: #a78bfa; }
        button {
            margin-top: 16px;
            width: 100%;
            background: #7c3aed;
            color: white;
            border: none;
            border-radius: 10px;
            padding: 14px;
            font-size: 1rem;
            font-weight: 600;
            cursor: pointer;
            transition: background 0.2s;
        }
        button:hover { background: #6d28d9; }
        .result {
            margin-top: 24px;
            padding: 20px;
            border-radius: 12px;
            text-align: center;
        }
        .result.fake {
            background: rgba(239,68,68,0.1);
            border: 1px solid rgba(239,68,68,0.4);
        }
        .result.legit {
            background: rgba(34,197,94,0.1);
            border: 1px solid rgba(34,197,94,0.4);
        }
        .result-icon { font-size: 2.5rem; margin-bottom: 8px; }
        .result-label { font-size: 1.4rem; font-weight: 700; margin-bottom: 6px; }
        .result.fake .result-label  { color: #f87171; }
        .result.legit .result-label { color: #4ade80; }
        .result-conf { font-size: 0.9rem; color: #999; }
        .footer { margin-top: 30px; font-size: 0.75rem; color: #555; text-align: center; }
    </style>
</head>
<body>
<div class="container">
    <h1>🕵️ Fake Job Detector</h1>
    <p class="subtitle">Paste a job description below to check if it's real or fraudulent.</p>

    <form method="POST" action="/">
        <label for="job_text">Job Description</label>
        <textarea id="job_text" name="job_text" placeholder="e.g. We are hiring a Software Engineer with 3+ years of Python experience...">{{ job_text or '' }}</textarea>
        <button type="submit">Analyze Posting →</button>
    </form>

    {% if result %}
    <div class="result {{ 'fake' if result == 'FAKE' else 'legit' }}">
        <div class="result-icon">{{ '🚨' if result == 'FAKE' else '✅' }}</div>
        <div class="result-label">{{ result }} Job Posting</div>
        <div class="result-conf">Confidence: {{ confidence }}%</div>
    </div>
    {% endif %}

    <div class="footer">NLP Assignment — Fake Job Posting Detection Model</div>
</div>
</body>
</html>
"""

@app.route('/', methods=['GET', 'POST'])
def index():
    result     = None
    confidence = None
    job_text   = None

    if request.method == 'POST':
        job_text   = request.form.get('job_text', '')
        cleaned    = preprocess_text(job_text)
        vectorized = tfidf.transform([cleaned])
        prediction = model.predict(vectorized)[0]
        conf_score = model.predict_proba(vectorized)[0][prediction] * 100
        result     = 'FAKE' if prediction == 1 else 'LEGIT'
        confidence = f'{conf_score:.1f}'

    return render_template_string(HTML_TEMPLATE,
                                  result=result,
                                  confidence=confidence,
                                  job_text=job_text)

if __name__ == '__main__':
    app.run(debug=True)
