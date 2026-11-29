import streamlit as st
import pandas as pd
import numpy as np

# Page configuration
st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")

# Cache data loading so the app runs fast
@st.cache_data
def load_data():
    movies = pd.read_pickle("movie_df.pkl")
    similarity = np.load("similarity.npy")
    return movies, similarity

movies_df, similarity = load_data()

# Recommendation logic (adapted from your Colab notebook)
def recommend(movie_title):
    movie_index = movies_df[movies_df['title'] == movie_title].index[0]
    distances = similarity[movie_index]
    movie_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:6]
    
    recommendations = []
    for idx, score in movie_list:
        title = movies_df.iloc[idx].title
        movie_id = movies_df.iloc[idx].movie_id
        recommendations.append((title, movie_id, round(score * 100, 1)))
    return recommendations

# --- UI Layout ---
st.title("🎬 Content-Based Movie Recommender")
st.markdown("Select a movie you enjoyed, and the system will find 5 similar titles based on genres, cast, crew, keywords, and plot.")

selected_movie = st.selectbox(
    "Search or select a movie:",
    movies_df['title'].values
)

if st.button("Get Recommendations", type="primary"):
    with st.spinner("Finding best matches..."):
        results = recommend(selected_movie)
        
    st.subheader(f"Top 5 Movies Similar to *{selected_movie}*:")
    
    # Display results in 5 clean columns
    cols = st.columns(5)
    for col, (title, movie_id, match_score) in zip(cols, results):
        with col:
            st.info(f"**{title}**")
            st.caption(f"Similarity Score: {match_score}%")
            st.caption(f"TMDB ID: `{movie_id}`")