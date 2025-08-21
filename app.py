import random
import json
import pickle
import re
from flask import Flask, request, render_template
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

# -----------------
# Text cleaning function
# -----------------
def clean_text(text):
    text = text.lower()  # lowercase
    text = re.sub(r'[^a-z0-9\s]', '', text)  # remove punctuation/special chars
    return text.strip()

# -----------------
# Load intents
# -----------------
with open("intents.json") as file:
    data = json.load(file)

# Prepare training data
X = []
y = []
responses = {}

for intent in data["intents"]:
    for pattern in intent["patterns"]:
        X.append(clean_text(pattern))  # clean patterns for training
        y.append(intent["tag"])
    responses[intent["tag"]] = intent["responses"]

# -----------------
# Train ML model (case-insensitive)
# -----------------
model = make_pipeline(TfidfVectorizer(), MultinomialNB())
model.fit(X, y)

# Save model for later use
with open("chatbot_model.pkl", "wb") as f:
    pickle.dump((model, responses), f)

# -----------------
# Flask app
# -----------------
app = Flask(__name__)

# Load model once (not on every request)
with open("chatbot_model.pkl", "rb") as f:
    model, responses = pickle.load(f)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/get")
def chatbot_response():
    msg = request.args.get("msg", "")
    cleaned_msg = clean_text(msg)  # clean user input
    tag = model.predict([cleaned_msg])[0]
    return random.choice(responses[tag])

if __name__ == "__main__":  # ✅ Corrected name check
    app.run(debug=True)
