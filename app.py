import streamlit as st
import pickle
import re
import nltk

from nltk.corpus import stopwords
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from langdetect import detect
from deep_translator import GoogleTranslator

# Download stopwords
nltk.download('stopwords')

# Load model and vectorizer
model = pickle.load(open('fake_news_model.pkl', 'rb'))
vectorizer = pickle.load(open('tfidf_vectorizer.pkl', 'rb'))

# Stopwords
stop_words = set(stopwords.words('english'))
extra_words = {'said', 'will', 'also', 'one', 'new'}
stop_words = stop_words.union(extra_words)

# Sentiment analyzer
sia = SentimentIntensityAnalyzer()

# Page settings
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="centered"
)

# Custom styling
st.markdown(
    """
    <style>
    .main {
        background-color: #f4f8fc;
    }

    .title {
        font-size: 40px;
        font-weight: bold;
        color: #0A3D62;
        text-align: center;
        margin-bottom: 10px;
    }

    .subtitle {
        font-size: 18px;
        color: #3C6382;
        text-align: center;
        margin-bottom: 30px;
    }

    .result-box {
        background-color: white;
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0px 2px 10px rgba(0,0,0,0.1);
        border-left: 6px solid #1B4F72;
        margin-top: 20px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Header
st.markdown(
    '<div class="title">Multilingual Emotion-Aware Fake News Detection</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">News Verification System with Emotion and Bias Analysis</div>',
    unsafe_allow_html=True
)

# Translation function
def translate_text(text):
    try:
        lang = detect(text)
        if lang != 'en':
            return GoogleTranslator(source='auto', target='en').translate(text)
        return text
    except:
        return text

# Cleaning function
def clean_text(text):
    text = re.sub(r'[^a-zA-Z]', ' ', str(text))
    text = text.lower().split()
    text = [word for word in text if word not in stop_words]
    return " ".join(text)

# Emotion detection
def get_emotion(text):
    score = sia.polarity_scores(str(text))['compound']

    if score >= 0.05:
        return "Positive"
    elif score <= -0.05:
        return "Negative"
    else:
        return "Neutral"

# Bias detection
def detect_bias(text):
    text = str(text).lower()

    fear_words = ['fear', 'panic', 'danger']
    hate_words = ['hate', 'violence', 'attack']
    propaganda_words = ['breaking', 'shocking', 'exclusive']

    if any(word in text for word in fear_words):
        return "Fear"
    elif any(word in text for word in hate_words):
        return "Hate"
    elif any(word in text for word in propaganda_words):
        return "Propaganda"
    else:
        return "Neutral"

# Prediction function
def predict_news(text):
    translated = translate_text(text)
    cleaned = clean_text(translated)
    vector = vectorizer.transform([cleaned])

    prediction = model.predict(vector)[0]
    probability = model.predict_proba(vector)[0]
    confidence = round(max(probability) * 100, 2)

    emotion = get_emotion(translated)
    bias = detect_bias(translated)

    return {
        "Translated Text": translated,
        "Prediction": "Real News" if prediction == 1 else "Fake News",
        "Confidence Score": f"{confidence}%",
        "Emotion": emotion,
        "Bias": bias
    }

# Input box
st.subheader("Enter News Text")

user_input = st.text_area(
    "Paste a news headline or article in English, Hindi, or Bengali",
    height=200
)

# Analyze button
if st.button("Analyze News"):

    if len(user_input.strip()) < 10:
        st.warning("Please enter a longer news text.")
    else:
        result = predict_news(user_input)

        st.markdown('<div class="result-box">', unsafe_allow_html=True)

        st.subheader("Analysis Result")

        if result["Prediction"] == "Fake News":
            st.error(f"Prediction: {result['Prediction']}")
        else:
            st.success(f"Prediction: {result['Prediction']}")

        st.write(f"Confidence Score: {result['Confidence Score']}")
        st.write(f"Emotion: {result['Emotion']}")
        st.write(f"Bias: {result['Bias']}")
        st.write(f"Translated Text: {result['Translated Text']}")

        confidence_value = int(float(result["Confidence Score"].replace("%", "")))
        st.progress(confidence_value)

        st.markdown('</div>', unsafe_allow_html=True)

