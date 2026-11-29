import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity
import os

st.set_page_config(
    page_title="CineMatch | Movies & TV Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #0f1117 0%, #161b26 100%);
        color: #f0f2f6;
    }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .hero-container {
        background: linear-gradient(90deg, rgba(216, 67, 21, 0.22) 0%, rgba(20, 25, 38, 0.92) 100%);
        border-left: 5px solid #d84315;
        padding: 1.6rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.3);
    }
    .hero-title { font-size: 2.2rem; font-weight: 800; margin: 0; color: #ffffff; }
    .hero-subtitle { font-size: 1rem; color: #b0b8c8; margin-top: 0.35rem; margin-bottom: 0; }
    .movie-card {
        background-color: #1c2230;
        border: 1px solid #2d3548;
        border-radius: 14px;
        padding: 1.25rem;
        height: 230px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        transition: transform 0.25s ease, border-color 0.25s ease;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25);
        margin-bottom: 1rem;
    }
    .movie-card:hover {
        transform: translateY(-6px);
        border-color: #d84315;
        box-shadow: 0 12px 24px rgba(216, 67, 21, 0.2);
    }
    .badge-row { display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.6rem; }
    .rank-badge {
        background-color: rgba(216, 67, 21, 0.2);
        color: #ff7043;
        font-weight: 700;
        font-size: 0.75rem;
        padding: 3px 10px;
        border-radius: 20px;
        border: 1px solid rgba(216, 67, 21, 0.4);
    }
    .type-badge-movie {
        background-color: rgba(33, 150, 243, 0.18);
        color: #64b5f6;
        font-weight: 700;
        font-size: 0.72rem;
        padding: 3px 8px;
        border-radius: 6px;
    }
    .type-badge-tv {
        background-color: rgba(156, 39, 176, 0.22);
        color: #ce93d8;
        font-weight: 700;
        font-size: 0.72rem;
        padding: 3px 8px;
        border-radius: 6px;
    }
    .movie-title {
        font-size: 1.08rem;
        font-weight: 700;
        color: #ffffff;
        line-height: 1.35;
        display: -webkit-box;
        -webkit-line-clamp: 3;
        -webkit-box-orient: vertical;
        overflow: hidden;
    }
    .card-footer { margin-top: auto; }
    .match-row { display: flex; justify-content: space-between; font-size: 0.85rem; color: #9aa5b8; margin-bottom: 5px; }
    .match-score { color: #4caf50; font-weight: 700; }
    .progress-bg { width: 100%; background-color: #2a3142; height: 6px; border-radius: 4px; overflow: hidden; margin-bottom: 8px; }
    .progress-fill { height: 100%; background: linear-gradient(90deg, #d84315, #ff8a65); border-radius: 4px; }
    .tmdb-tag { font-size: 0.75rem; color: #6c788e; font-family: monospace; }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    if not os.path.exists("media_df.pkl") or not os.path.exists("vectors.npz"):
        st.error("Model files missing! Run `python build_model.py` first.")
        st.stop()
    df = pd.read_pickle("media_df.pkl")
    vectors = load_npz("vectors.npz")
    return df, vectors

media_df, vectors = load_data()

def recommend(selected_display_title, filter_type="All", top_n=5):
    idx = media_df[media_df['display_title'] == selected_display_title].index[0]
    sim_scores = cosine_similarity(vectors[idx], vectors).flatten()
    sorted_indices = np.argsort(sim_scores)[::-1]
    
    recommendations = []
    for i in sorted_indices:
        if i == idx:
            continue
        row = media_df.iloc[i]
        if filter_type != "All" and row['type'] != filter_type:
            continue
        recommendations.append({
            "title": row['title'],
            "type": row['type'],
            "id": row['id'],
            "score": round(float(sim_scores[i]) * 100, 1)
        })
        if len(recommendations) == top_n:
            break
    return recommendations, sim_scores

# --- Header ---
st.markdown("""
<div class="hero-container">
    <h1 class="hero-title">🎬 CineMatch AI — Movies & TV Series</h1>
    <p class="hero-subtitle">Content-based recommendation engine & catalog analytics powered by TF-IDF and Cosine Similarity.</p>
</div>
""", unsafe_allow_html=True)

# --- Tabs ---
tab_rec, tab_eda = st.tabs(["🎯 Recommendations", "📊 Dataset & Similarity Analytics"])

# ==========================================
# TAB 1: RECOMMENDER ENGINE
# ==========================================
with tab_rec:
    col1, col2, col3 = st.columns([3, 1.3, 1], vertical_alignment="bottom")

    with col1:
        selected_title = st.selectbox(
            "Search a Movie or TV Series:",
            media_df['display_title'].values
        )
    with col2:
        content_filter = st.selectbox(
            "Recommend:",
            options=["All", "Movie", "TV Series"],
            index=0
        )
    with col3:
        num_recs = st.selectbox(
            "Results:",
            options=[5, 8, 10],
            index=0
        )

    results, all_sim_scores = recommend(selected_title, filter_type=content_filter, top_n=num_recs)

    st.markdown(f"### Top {len(results)} Recommendations for **{selected_title}**")
    st.write("")

    for row_start in range(0, len(results), 5):
        row_items = results[row_start:row_start + 5]
        cols = st.columns(5)
        
        for i, (col, item) in enumerate(zip(cols, row_items)):
            rank = row_start + i + 1
            bar_width = min(int(item['score'] * 2.2), 100)
            badge_class = "type-badge-movie" if item['type'] == "Movie" else "type-badge-tv"
            
            with col:
                st.markdown(f"""
                <div class="movie-card">
                    <div>
                        <div class="badge-row">
                            <span class="rank-badge">#{rank}</span>
                            <span class="{badge_class}">{item['type'].upper()}</span>
                        </div>
                        <div class="movie-title" title="{item['title']}">{item['title']}</div>
                    </div>
                    <div class="card-footer">
                        <div class="match-row">
                            <span>Match</span>
                            <span class="match-score">{item['score']}%</span>
                        </div>
                        <div class="progress-bg">
                            <div class="progress-fill" style="width: {bar_width}%;"></div>
                        </div>
                        <div class="tmdb-tag">TMDB ID: {item['id']}</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

    # Live Similarity Bar Chart for the selected title
    with st.expander("📈 View Similarity Score Breakdown Chart", expanded=True):
        rec_chart_df = pd.DataFrame(results).iloc[::-1]
        fig_rec = px.bar(
            rec_chart_df,
            x="score",
            y="title",
            color="type",
            orientation="h",
            text="score",
            color_discrete_map={"Movie": "#d84315", "TV Series": "#9c27b0"},
            labels={"score": "Cosine Similarity (%)", "title": "", "type": "Category"},
            title=f"Match Strength for Top {len(results)} Picks"
        )
        fig_rec.update_traces(texttemplate="%{text}%", textposition="outside")
        fig_rec.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#f0f2f6",
            height=340,
            margin=dict(l=10, r=30, t=45, b=10)
        )
        st.plotly_chart(fig_rec, use_container_width=True)

# ==========================================
# TAB 2: DATASET ANALYTICS DASHBOARD
# ==========================================
with tab_eda:
    # KPI Metric Row
    total_titles = len(media_df)
    movie_count = int((media_df['type'] == 'Movie').sum())
    tv_count = int((media_df['type'] == 'TV Series').sum())
    avg_rating = round(media_df['rating'].dropna().mean(), 2) if 'rating' in media_df.columns else "N/A"

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Indexed Titles", f"{total_titles:,}")
    m2.metric("Movies", f"{movie_count:,}")
    m3.metric("TV Series", f"{tv_count:,}")
    m4.metric("Average Rating", f"{avg_rating} / 10")

    st.divider()

    chart_col1, chart_col2 = st.columns(2)

    # Chart 1: Movies vs TV Series Donut Chart
    with chart_col1:
        type_counts = media_df['type'].value_counts().reset_index()
        type_counts.columns = ['Type', 'Count']
        fig_pie = px.pie(
            type_counts,
            names='Type',
            values='Count',
            hole=0.5,
            color='Type',
            color_discrete_map={"Movie": "#d84315", "TV Series": "#9c27b0"},
            title="Catalog Composition: Movies vs. TV Series"
        )
        fig_pie.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#f0f2f6"
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    # Chart 2: Top 12 Genres Bar Chart
    with chart_col2:
        if 'genres_list' in media_df.columns:
            exploded_genres = media_df.explode('genres_list')
            top_genres = exploded_genres['genres_list'].dropna().value_counts().head(12).reset_index()
            top_genres.columns = ['Genre', 'Count']
            fig_genres = px.bar(
                top_genres.iloc[::-1],
                x='Count',
                y='Genre',
                orientation='h',
                color='Count',
                color_continuous_scale=['#ff8a65', '#d84315'],
                title="Top 12 Genres Across Movies & TV Series"
            )
            fig_genres.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#f0f2f6",
                showlegend=False,
                coloraxis_showscale=False
            )
            st.plotly_chart(fig_genres, use_container_width=True)

    chart_col3, chart_col4 = st.columns(2)

    # Chart 3: Release Year Trend (1990 - Present)
    with chart_col3:
        if 'year' in media_df.columns:
            yearly = media_df[(media_df['year'] >= 1990) & (media_df['year'] <= 2026)]
            yearly_counts = yearly.groupby(['year', 'type']).size().reset_index(name='Count')
            fig_year = px.area(
                yearly_counts,
                x='year',
                y='Count',
                color='type',
                color_discrete_map={"Movie": "#d84315", "TV Series": "#9c27b0"},
                labels={"year": "Release Year", "Count": "Titles Released", "type": "Type"},
                title="Releases Over Time (1990–Present)"
            )
            fig_year.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#f0f2f6"
            )
            st.plotly_chart(fig_year, use_container_width=True)

    # Chart 4: Audience Rating Distribution
    with chart_col4:
        if 'rating' in media_df.columns:
            valid_ratings = media_df[media_df['rating'] > 0]
            fig_rating = px.histogram(
                valid_ratings,
                x='rating',
                color='type',
                nbins=25,
                barmode='overlay',
                opacity=0.75,
                color_discrete_map={"Movie": "#d84315", "TV Series": "#9c27b0"},
                labels={"rating": "TMDB Rating (0–10)", "type": "Type"},
                title="Audience Rating Distribution"
            )
            fig_rating.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#f0f2f6"
            )
            st.plotly_chart(fig_rating, use_container_width=True)