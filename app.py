import streamlit as st
import pandas as pd
import pickle
import os
import string
import nltk

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.utils.validation import check_is_fitted
from sklearn.exceptions import NotFittedError

# ------------------ NLTK SETUP ------------------
nltk.download("punkt")
nltk.download("stopwords")

ps = PorterStemmer()

def transform_text(text):
    text = text.lower()
    tokens = nltk.word_tokenize(text)

    tokens = [i for i in tokens if i.isalnum()]
    tokens = [i for i in tokens if i not in stopwords.words("english")]
    tokens = [ps.stem(i) for i in tokens]

    return " ".join(tokens)

# ------------------ PATHS ------------------
MODEL_PATH = "model.pkl"
VEC_PATH = "vectorizer.pkl"

# ------------------ LOAD OR TRAIN ------------------
def load_or_train():
    if os.path.exists(MODEL_PATH) and os.path.exists(VEC_PATH):
        try:
            with open(MODEL_PATH, "rb") as f:
                model = pickle.load(f)
            with open(VEC_PATH, "rb") as f:
                vectorizer = pickle.load(f)

            check_is_fitted(model)
            return model, vectorizer

        except (NotFittedError, EOFError):
            pass

    # -------- TRAIN FROM SCRATCH --------
    df = pd.read_csv("spam.csv", encoding="latin-1")
    df = df[["v1", "v2"]]
    df.columns = ["label", "text"]

    df["label"] = df["label"].map({"ham": 0, "spam": 1})
    df["text"] = df["text"].apply(transform_text)

    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(df["text"])
    y = df["label"]

    model = MultinomialNB()
    model.fit(X, y)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    with open(VEC_PATH, "wb") as f:
        pickle.dump(vectorizer, f)

    return model, vectorizer

model, vectorizer = load_or_train()

# ------------------ STREAMLIT UI ------------------
st.title("SMS Spam Detector Chatbot 📱")

input_sms = st.text_area("Enter your message")

if st.button("Predict"):
    if input_sms.strip() == "":
        st.warning("Please enter a message.")
    else:
        transformed = transform_text(input_sms)
        vector_input = vectorizer.transform([transformed])
        prediction = model.predict(vector_input)[0]

        if prediction == 1:
            st.error("Spam Message Be Careful!🚫")
        else:
            st.success("Non Spam Message")
# ------------------ STREAMLIT UI ------------------    