import streamlit as st
import pandas as pd
import numpy as np
import pickle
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
        padding: 1.5rem 2rem;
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
        height: 250px;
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
    .badge-row { display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.55rem; }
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
        font-size: 1.06rem;
        font-weight: 700;
        color: #ffffff;
        line-height: 1.3;
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
        overflow: hidden;
    }
    .meta-line {
        font-size: 0.78rem;
        color: #9aa5b8;
        margin-top: 0.35rem;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .card-footer { margin-top: auto; }
    .match-row { display: flex; justify-content: space-between; font-size: 0.85rem; color: #9aa5b8; margin-bottom: 5px; }
    .match-score { color: #4caf50; font-weight: 700; }
    .progress-bg { width: 100%; background-color: #2a3142; height: 6px; border-radius: 4px; overflow: hidden; margin-bottom: 8px; }
    .progress-fill { height: 100%; background: linear-gradient(90deg, #d84315, #ff8a65); border-radius: 4px; }
    .tmdb-tag { font-size: 0.74rem; color: #6c788e; font-family: monospace; }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    if not os.path.exists("media_df.pkl") or not os.path.exists("vectors.npz"):
        st.error("Model files missing! Run `python build_model.py` first.")
        st.stop()
    df = pd.read_pickle("media_df.pkl")
    vectors = load_npz("vectors.npz")
    vocab = None
    if os.path.exists("vocab.pkl"):
        with open("vocab.pkl", "rb") as f:
            vocab = pickle.load(f)
    return df, vectors, vocab

media_df, vectors, vocab = load_data()

has_genres = 'genres_list' in media_df.columns
has_rating = 'rating' in media_df.columns
has_year = 'year' in media_df.columns

all_genres = []
if has_genres:
    exploded = media_df['genres_list'].dropna().explode()
    all_genres = sorted([g for g in exploded.unique() if isinstance(g, str) and g.strip()])

def recommend(selected_display_title, out_type="All", out_genres=None, min_rating=0.0, top_n=5):
    idx = media_df[media_df['display_title'] == selected_display_title].index[0]
    row_vec = vectors[idx]
    sim_scores = cosine_similarity(row_vec, vectors).flatten()
    sorted_indices = np.argsort(sim_scores)[::-1]
    
    recommendations = []
    for i in sorted_indices:
        if i == idx:
            continue
        row = media_df.iloc[i]

        if out_type != "All" and row['type'] != out_type:
            continue

        if has_rating and min_rating > 0:
            r_val = row['rating'] if pd.notna(row['rating']) else 0.0
            if r_val < min_rating:
                continue

        row_genres = row['genres_list'] if (has_genres and isinstance(row['genres_list'], list)) else []
        if out_genres:
            if not any(g in row_genres for g in out_genres):
                continue

        recommendations.append({
            "title": row['title'],
            "type": row['type'],
            "id": row['id'],
            "year": int(row['year']) if (has_year and pd.notna(row['year'])) else None,
            "rating": round(float(row['rating']), 1) if (has_rating and pd.notna(row['rating'])) else None,
            "genres": ", ".join(row_genres[:3]) if row_genres else "N/A",
            "score": round(float(sim_scores[i]) * 100, 1)
        })
        if len(recommendations) == top_n:
            break
    return recommendations, idx

def style_fig(fig, height=380):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#f0f2f6",
        height=height,
        margin=dict(l=15, r=20, t=50, b=20)
    )
    return fig

# --- Header ---
st.markdown("""
<div class="hero-container">
    <h1 class="hero-title">🎬 CineMatch AI — Movies & TV Series</h1>
    <p class="hero-subtitle">Filter, search, and discover similar Movies & TV Shows with deep catalog & model analytics.</p>
</div>
""", unsafe_allow_html=True)

tab_rec, tab_eda = st.tabs(["🎯 Search & Recommendations", "📊 Exploratory & Model Analytics"])

# ==========================================
# TAB 1: SEARCH + FILTERS + RECOMMENDATIONS
# ==========================================
with tab_rec:
    left_col, right_col = st.columns(2)

    with left_col:
        st.markdown("#### 1️⃣ Find a Movie or Series You Liked")
        f1, f2 = st.columns(2)
        with f1:
            search_type = st.selectbox("Browse Category:", ["All", "Movie", "TV Series"], key="search_type")
        with f2:
            search_genre = st.selectbox("Filter Search by Genre:", ["All Genres"] + all_genres, key="search_genre")

        filtered_catalog = media_df.copy()
        if search_type != "All":
            filtered_catalog = filtered_catalog[filtered_catalog['type'] == search_type]
        if search_genre != "All Genres" and has_genres:
            filtered_catalog = filtered_catalog[
                filtered_catalog['genres_list'].apply(lambda g: isinstance(g, list) and search_genre in g)
            ]

        if filtered_catalog.empty:
            st.warning("No titles match your search filter. Showing full catalog.")
            filtered_catalog = media_df

        selected_title = st.selectbox(
            f"Select Title ({len(filtered_catalog):,} available):",
            filtered_catalog['display_title'].values,
            key="selected_title"
        )

    with right_col:
        st.markdown("#### 2️⃣ Customize Your Recommendations")
        o1, o2, o3 = st.columns([1.2, 1.2, 1])
        with o1:
            rec_type = st.selectbox("Recommend Type:", ["All", "Movie", "TV Series"], key="rec_type")
        with o2:
            min_rating = st.slider("Min Rating:", 0.0, 9.0, 0.0, 0.5, key="min_rating")
        with o3:
            num_recs = st.selectbox("Count:", [5, 8, 10], index=0, key="num_recs")

        rec_genres = st.multiselect(
            "Filter Recommendations by Genre (optional):",
            options=all_genres,
            placeholder="Any genre...",
            key="rec_genres"
        )

    st.divider()

    results, selected_idx = recommend(
        selected_title,
        out_type=rec_type,
        out_genres=rec_genres,
        min_rating=min_rating,
        top_n=num_recs
    )

    if not results:
        st.warning("No recommendations matched your output filters. Try lowering the Minimum Rating or clearing Genre filters.")
    else:
        st.markdown(f"### Top {len(results)} Matches for **{selected_title}**")
        st.write("")

        for row_start in range(0, len(results), 5):
            row_items = results[row_start:row_start + 5]
            cols = st.columns(5)
            
            for i, (col, item) in enumerate(zip(cols, row_items)):
                rank = row_start + i + 1
                bar_width = min(int(item['score'] * 2.2), 100)
                badge_class = "type-badge-movie" if item['type'] == "Movie" else "type-badge-tv"
                year_str = f"{item['year']}" if item['year'] else "N/A"
                rating_str = f"⭐ {item['rating']}" if item['rating'] else "⭐ N/A"
                
                with col:
                    st.markdown(f"""
                    <div class="movie-card">
                        <div>
                            <div class="badge-row">
                                <span class="rank-badge">#{rank}</span>
                                <span class="{badge_class}">{item['type'].upper()}</span>
                            </div>
                            <div class="movie-title" title="{item['title']}">{item['title']}</div>
                            <div class="meta-line">{year_str} • {rating_str}</div>
                            <div class="meta-line" title="{item['genres']}">{item['genres']}</div>
                        </div>
                        <div class="card-footer">
                            <div class="match-row">
                                <span>Similarity</span>
                                <span class="match-score">{item['score']}%</span>
                            </div>
                            <div class="progress-bg">
                                <div class="progress-fill" style="width: {bar_width}%;"></div>
                            </div>
                            <div class="tmdb-tag">TMDB ID: {item['id']}</div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

        # Model Explainability: Similarity Scores + Top TF-IDF Keyword Tokens
        with st.expander("🧠 Model Explainability: Why were these recommended?", expanded=False):
            exp_c1, exp_c2 = st.columns(2)
            with exp_c1:
                rec_chart_df = pd.DataFrame(results).iloc[::-1]
                fig_rec = px.bar(
                    rec_chart_df,
                    x="score",
                    y="title",
                    color="type",
                    orientation="h",
                    text="score",
                    color_discrete_map={"Movie": "#d84315", "TV Series": "#9c27b0"},
                    labels={"score": "Cosine Similarity (%)", "title": ""},
                    title="Cosine Similarity Scores"
                )
                fig_rec.update_traces(texttemplate="%{text}%", textposition="outside")
                st.plotly_chart(style_fig(fig_rec, 320), use_container_width=True)

            with exp_c2:
                if vocab is not None:
                    vec_arr = vectors[selected_idx].toarray().flatten()
                    top_tok_idx = np.argsort(vec_arr)[::-1][:10]
                    tok_df = pd.DataFrame({
                        "Keyword Token": [vocab[i] for i in top_tok_idx if vec_arr[i] > 0],
                        "TF-IDF Weight": [round(float(vec_arr[i]), 3) for i in top_tok_idx if vec_arr[i] > 0]
                    }).iloc[::-1]
                    fig_tok = px.bar(
                        tok_df,
                        x="TF-IDF Weight",
                        y="Keyword Token",
                        orientation="h",
                        color="TF-IDF Weight",
                        color_continuous_scale=["#64b5f6", "#1e88e5"],
                        title=f"Top 10 Driving Features for '{selected_title}'"
                    )
                    fig_tok.update_layout(coloraxis_showscale=False)
                    st.plotly_chart(style_fig(fig_tok, 320), use_container_width=True)

# ==========================================
# TAB 2: DIVERSE EXPLORATORY ANALYTICS
# ==========================================
with tab_eda:
    # KPI Row
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Indexed Titles", f"{len(media_df):,}")
    m2.metric("Movies", f"{int((media_df['type'] == 'Movie').sum()):,}")
    m3.metric("TV Series", f"{int((media_df['type'] == 'TV Series').sum()):,}")
    m4.metric("Avg Audience Rating", f"{round(media_df['rating'].dropna().mean(), 2)} / 10" if has_rating else "N/A")

    st.divider()

    # ROW 1: Box Plot (Rating Distribution by Genre) + Treemap (Category -> Language Hierarchy)
    r1_c1, r1_c2 = st.columns(2)

    with r1_c1:
        if has_genres and has_rating:
            exp_df = media_df.explode('genres_list').dropna(subset=['genres_list', 'rating'])
            exp_df = exp_df[exp_df['rating'] > 0]
            top_8_genres = exp_df['genres_list'].value_counts().head(8).index
            box_df = exp_df[exp_df['genres_list'].isin(top_8_genres)]
            fig_box = px.box(
                box_df,
                x="genres_list",
                y="rating",
                color="genres_list",
                labels={"genres_list": "Genre", "rating": "TMDB Rating"},
                title="1. Rating Spread & Outliers by Top 8 Genres (Box Plot)"
            )
            fig_box.update_layout(showlegend=False)
            st.plotly_chart(style_fig(fig_box, 400), use_container_width=True)

    with r1_c2:
        if 'language' in media_df.columns:
            tree_df = media_df.copy()
            top_langs = tree_df['language'].value_counts().head(8).index
            tree_df['lang_group'] = tree_df['language'].apply(lambda x: x if x in top_langs else 'OTHER')
            tree_counts = tree_df.groupby(['type', 'lang_group']).size().reset_index(name='Count')
            fig_tree = px.treemap(
                tree_counts,
                path=['type', 'lang_group'],
                values='Count',
                color='type',
                color_discrete_map={"Movie": "#d84315", "TV Series": "#7b1fa2"},
                title="2. Catalog Hierarchy: Format & Original Language (Treemap)"
            )
            st.plotly_chart(style_fig(fig_tree, 400), use_container_width=True)

    # ROW 2: Scatter Plot (Budget vs Revenue) + Correlation Heatmap
    r2_c1, r2_c2 = st.columns(2)

    with r2_c1:
        if 'budget' in media_df.columns and 'revenue' in media_df.columns:
            fin_df = media_df[(media_df['budget'] > 1_000_000) & (media_df['revenue'] > 1_000_000)].copy()
            fin_df['Budget ($M)'] = (fin_df['budget'] / 1e6).round(1)
            fin_df['Revenue ($M)'] = (fin_df['revenue'] / 1e6).round(1)
            fig_scatter = px.scatter(
                fin_df,
                x="Budget ($M)",
                y="Revenue ($M)",
                size="popularity" if 'popularity' in fin_df.columns else None,
                color="rating" if has_rating else None,
                hover_name="title",
                color_continuous_scale="YlOrRd",
                opacity=0.75,
                title="3. Movie Budget vs. Box Office Revenue (Bubble Scatter)"
            )
            st.plotly_chart(style_fig(fig_scatter, 400), use_container_width=True)

    with r2_c2:
        num_cols = [c for c in ['rating', 'popularity', 'vote_count', 'runtime', 'budget', 'revenue'] if c in media_df.columns]
        if len(num_cols) >= 3:
            corr_matrix = media_df[num_cols].corr().round(2)
            fig_heat = px.imshow(
                corr_matrix,
                text_auto=True,
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="4. Feature Correlation Matrix (Heatmap)"
            )
            st.plotly_chart(style_fig(fig_heat, 400), use_container_width=True)

    # ROW 3: Release Decade Trend (Area) + Top Directors/Creators (Horizontal Bar)
    r3_c1, r3_c2 = st.columns(2)

    with r3_c1:
        if has_year:
            yearly = media_df[(media_df['year'] >= 1990) & (media_df['year'] <= 2026)]
            yearly_counts = yearly.groupby(['year', 'type']).size().reset_index(name='Count')
            fig_year = px.area(
                yearly_counts,
                x='year',
                y='Count',
                color='type',
                color_discrete_map={"Movie": "#d84315", "TV Series": "#9c27b0"},
                labels={"year": "Release Year", "Count": "Titles"},
                title="5. Production Growth Timeline (1990–Present)"
            )
            st.plotly_chart(style_fig(fig_year, 380), use_container_width=True)

    with r3_c2:
        if 'creator' in media_df.columns:
            top_creators = media_df[media_df['creator'] != 'Unknown']['creator'].value_counts().head(10).reset_index()
            top_creators.columns = ['Creator / Director', 'Titles']
            fig_creators = px.bar(
                top_creators.iloc[::-1],
                x='Titles',
                y='Creator / Director',
                orientation='h',
                text='Titles',
                color='Titles',
                color_continuous_scale=['#ff8a65', '#d84315'],
                title="6. Top 10 Most Prolific Directors & Showrunners"
            )
            fig_creators.update_traces(textposition="outside")
            fig_creators.update_layout(coloraxis_showscale=False)
            st.plotly_chart(style_fig(fig_creators, 380), use_container_width=True)