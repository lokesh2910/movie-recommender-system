# 🎬 Content-Based Movie Recommender System

A content-based movie recommendation web application built with **Python**, **Scikit-Learn**, and **Streamlit** using the TMDB 5000 Movie Dataset.

## How It Works
1. **Feature Engineering:** Combines plot overview, genres, keywords, top 3 cast members, and director into a unified text tag for each movie.
2. **Text Preprocessing:** Applies lowercase normalization, space removal on entity names, and Porter Stemming via NLTK.
3. **Vectorization & Similarity:** Converts tags into a 5,000-feature Bag-of-Words matrix using `CountVectorizer` and computes pairwise **Cosine Similarity** across 4,806 movies.
4. **Interactive UI:** Built with Streamlit to search titles and display the top 5 closest matches with similarity percentages.

## Local Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/lokesh2910/movie-recommender-system.git](https://github.com/lokesh2910/movie-recommender-system.git)
   cd movie-recommender-system"# movie-recommender-system" 
