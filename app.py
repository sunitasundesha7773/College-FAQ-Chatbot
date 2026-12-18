import streamlit as st
import pandas as pd
import nltk
import re

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download required NLTK resources
for resource in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
    nltk.download(resource, quiet=True)

# Page settings
st.set_page_config(
    page_title="College FAQ Chatbot",
    page_icon="🤖"
)

st.title("🤖 College FAQ Chatbot")
st.write("Ask me anything about college!")

# Text preprocessing
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def preprocess(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = word_tokenize(text)

    words = [
        lemmatizer.lemmatize(word)
        for word in tokens
        if word not in stop_words and len(word) > 1
    ]

    return " ".join(words)


# Load FAQ data and prepare TF-IDF
@st.cache_resource
def load_chatbot():
    df = pd.read_csv("faqs.csv")

    df["clean_question"] = df["question"].apply(preprocess)

    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    faq_vectors = vectorizer.fit_transform(df["clean_question"])

    return df, vectorizer, faq_vectors


df, vectorizer, faq_vectors = load_chatbot()

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])


# User input
user_question = st.chat_input("Ask your question here...")

if user_question:
    # Display user question
    st.session_state.messages.append({
        "role": "user",
        "content": user_question
    })

    with st.chat_message("user"):
        st.write(user_question)

    # Preprocess user question
    clean_question = preprocess(user_question)

    if not clean_question:
        answer = "Please enter a meaningful question."
    else:
        # Convert question into TF-IDF vector
        user_vector = vectorizer.transform([clean_question])

        # Calculate cosine similarity
        similarity = cosine_similarity(
            user_vector, faq_vectors
        )

        # Find the most similar FAQ
        best_match = similarity.argmax()
        score = similarity[0][best_match]

        # Set minimum similarity threshold
        if score >= 0.45:
            answer = df.iloc[best_match]["answer"]
        else:
            answer = (
                "Sorry, I couldn't understand your question. "
                "Please try asking in a different way."
            )

    # Display chatbot response
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })

    with st.chat_message("assistant"):
        st.write(answer)