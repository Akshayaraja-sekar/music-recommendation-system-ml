# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
"""

import streamlit as st
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ------------------ PAGE CONFIG ------------------
st.set_page_config(
    page_title="Music Recommender 🎵",
    page_icon="🎧",
    layout="centered"
)

st.title("🎶 Instant Music Recommender")
st.write("Lyrics-based recommendation using TF-IDF & Cosine Similarity")

# ------------------ LOAD DATA ------------------
@st.cache_data
def load_data():
    df = pd.read_csv("spotify_millsongdata.csv")
    df = df.dropna(subset=["song", "text"])
    df = df.sample(8000, random_state=42)  # reduce size for speed
    return df.reset_index(drop=True)

df = load_data()

# ------------------ TEXT CLEANING (NO NLTK) ------------------
def clean_text(text):
    text = re.sub(r"[^a-zA-Z ]", "", str(text))
    return text.lower()

df["cleaned_text"] = df["text"].apply(clean_text)

# ------------------ TF-IDF ------------------
@st.cache_resource
def vectorize_text(text_data):
    tfidf = TfidfVectorizer(
        stop_words="english",
        max_features=5000
    )
    matrix = tfidf.fit_transform(text_data)
    return matrix

tfidf_matrix = vectorize_text(df["cleaned_text"])

# ------------------ COSINE SIMILARITY ------------------

def compute_similarity(matrix):
    return cosine_similarity(matrix)

cosine_sim = compute_similarity(tfidf_matrix)

# ------------------ RECOMMEND FUNCTION ------------------
def recommend_songs(song_name, top_n=5):
    idx = df[df["song"].str.lower() == song_name.lower()].index
    if len(idx) == 0:
        return None

    idx = idx[0]
    scores = list(enumerate(cosine_sim[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:top_n+1]

    song_indices = [i[0] for i in scores]
    result = df.loc[song_indices, ["artist", "song"]].reset_index(drop=True)
    result.index += 1
    result.index.name = "S.No."

    return result

# ------------------ STREAMLIT UI ------------------
song_list = sorted(df["song"].unique())
selected_song = st.selectbox("🎵 Select a song:", song_list)

if st.button("🚀 Recommend Similar Songs"):
    with st.spinner("Finding similar songs..."):
        recommendations = recommend_songs(selected_song)

        if recommendations is None:
            st.warning("Song not found.")
        else:
            st.success("Top similar songs:")
            st.table(recommendations)