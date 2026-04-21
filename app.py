import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

movies = pd.read_csv('movies.csv')
movies['genres'] = movies['genres'].str.replace('|', ' ')

tfidf = TfidfVectorizer()
tfidf_matrix = tfidf.fit_transform(movies['genres'])
similarity = cosine_similarity(tfidf_matrix)

def recommend(movie_name):
    idx = movies[movies['title'] == movie_name].index[0]
    scores = list(enumerate(similarity[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:6]
    return [movies.iloc[i[0]]['title'] for i in scores]

st.title("Movie Recommendation System")

movie = st.selectbox("Select a movie", movies['title'].values)

if st.button("Recommend"):
    results = recommend(movie)
    for r in results:
        st.write(r)