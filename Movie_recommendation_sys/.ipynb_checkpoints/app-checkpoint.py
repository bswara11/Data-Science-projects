import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Title
st.title("🎬 Movie Recommendation System")

# Load dataset
@st.cache_data
def load_data():
    url = "https://raw.githubusercontent.com/rashida048/Some-NLP-Projects/master/movie_dataset.csv"
    df = pd.read_csv(url)
    return df

df = load_data()

# Preprocess
features = ['keywords', 'cast', 'genres', 'director']
for feature in features:
    df[feature] = df[feature].fillna('')

def combine_features(row):
    return row['keywords'] + " " + row['cast'] + " " + row['genres'] + " " + row['director']

df["combined_features"] = df.apply(combine_features, axis=1)

# Vectorization
cv = CountVectorizer()
count_matrix = cv.fit_transform(df["combined_features"])

# Similarity
similarity = cosine_similarity(count_matrix)

# Helper functions
def get_title_from_index(index):
    return df[df.index == index]["title"].values[0]

def get_index_from_title(title):
    return df[df.title == title]["index"].values[0]

def recommend(movie_name):
    movie_index = get_index_from_title(movie_name)
    similar_movies = list(enumerate(similarity[movie_index]))
    sorted_movies = sorted(similar_movies, key=lambda x: x[1], reverse=True)
    
    recommended = []
    for movie in sorted_movies[1:6]:
        recommended.append(get_title_from_index(movie[0]))
    return recommended

# 🔍 Search Box
movie_list = df["title"].values

selected_movie = st.selectbox("Search for a movie:", movie_list)

# Button
if st.button("Recommend"):
    try:
        recommendations = recommend(selected_movie)
        
        st.subheader("Top Recommendations:")
        for i, movie in enumerate(recommendations):
            st.write(f"{i+1}. {movie}")
    except:
        st.error("Something went wrong!")