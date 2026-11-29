import ast
import os
import glob
import pickle
import kagglehub
import numpy as np
import pandas as pd
from scipy.sparse import save_npz
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer

ps = PorterStemmer()

def stem_text(text):
    return " ".join([ps.stem(word) for word in str(text).lower().split()])

def parse_movie_json(obj, limit=None, remove_spaces=True):
    items = [
        i['name'].replace(" ", "") if remove_spaces else i['name']
        for i in ast.literal_eval(obj)
    ]
    return items[:limit] if limit else items

def fetch_director(obj, remove_spaces=True):
    for i in ast.literal_eval(obj):
        if i['job'] == 'Director':
            return [i['name'].replace(" ", "") if remove_spaces else i['name']]
    return []

def clean_list_col(series, remove_spaces=True):
    def _parse(val):
        if pd.isna(val) or not str(val).strip():
            return []
        text = str(val).replace("[", "").replace("]", "").replace("'", "").replace('"', "")
        return [
            item.strip().replace(" ", "") if remove_spaces else item.strip()
            for item in text.split(",") if item.strip()
        ]
    return series.apply(_parse)

def find_file(filename):
    matches = glob.glob(f"**/{filename}", recursive=True)
    if not matches:
        raise FileNotFoundError(f"Could not find '{filename}' anywhere inside {os.getcwd()}")
    return matches[0]

def prepare_movies():
    print("1. Locating and processing Movies dataset...")
    movies = pd.read_csv(find_file('tmdb_5000_movies.csv'))
    credits = pd.read_csv(find_file('tmdb_5000_credits.csv'))
    movies = movies.merge(credits, on='title')
    movies = movies.dropna(subset=['movie_id', 'title', 'overview', 'genres', 'keywords', 'cast', 'crew']).copy()

    raw_genres = movies['genres'].apply(lambda x: parse_movie_json(x, remove_spaces=False))
    raw_director = movies['crew'].apply(lambda x: (fetch_director(x, remove_spaces=False) or ["Unknown"])[0])

    movies['genres'] = movies['genres'].apply(parse_movie_json)
    movies['keywords'] = movies['keywords'].apply(parse_movie_json)
    movies['cast'] = movies['cast'].apply(lambda x: parse_movie_json(x, limit=3))
    movies['crew'] = movies['crew'].apply(fetch_director)
    movies['overview'] = movies['overview'].apply(lambda x: x.split())

    movies['tags'] = (
        movies['overview'] + movies['genres'] + movies['keywords'] + movies['cast'] + movies['crew']
    ).apply(lambda x: " ".join(x))

    return pd.DataFrame({
        'id': movies['movie_id'],
        'title': movies['title'],
        'type': 'Movie',
        'genres_list': raw_genres,
        'creator': raw_director,
        'language': movies['original_language'].fillna('en').str.upper(),
        'year': pd.to_datetime(movies['release_date'], errors='coerce').dt.year,
        'rating': pd.to_numeric(movies['vote_average'], errors='coerce'),
        'vote_count': pd.to_numeric(movies['vote_count'], errors='coerce'),
        'popularity': pd.to_numeric(movies['popularity'], errors='coerce'),
        'runtime': pd.to_numeric(movies['runtime'], errors='coerce'),
        'budget': pd.to_numeric(movies['budget'], errors='coerce'),
        'revenue': pd.to_numeric(movies['revenue'], errors='coerce'),
        'tags': movies['tags']
    })

def prepare_tv_series(top_k=6000):
    print("2. Loading & processing TV Series dataset from local Kaggle cache...")
    dataset_dir = kagglehub.dataset_download("bourdier/all-tv-series-details-dataset")
    csv_files = glob.glob(os.path.join(dataset_dir, "*.csv"))
    tv_df = pd.read_csv(csv_files[0], low_memory=False)

    col_map = {c.lower().strip(): c for c in tv_df.columns}
    title_col = col_map.get('name') or col_map.get('title') or col_map.get('original_name')
    overview_col = col_map.get('overview') or col_map.get('description') or col_map.get('plot')
    id_col = col_map.get('id') or col_map.get('tmdb_id')

    tv_df = tv_df.dropna(subset=[title_col, overview_col]).copy()
    tv_df = tv_df[tv_df[overview_col].astype(str).str.strip().str.len() > 15]

    sort_cols = [col_map[c] for c in ['vote_count', 'popularity', 'vote_average'] if c in col_map]
    if sort_cols:
        tv_df = tv_df.sort_values(by=sort_cols, ascending=False).head(top_k)
    else:
        tv_df = tv_df.head(top_k)

    tag_lists = tv_df[overview_col].apply(lambda x: str(x).split()).tolist()

    for key in ['tagline', 'type', 'status', 'origin_country', 'original_language']:
        if key in col_map:
            col_tokens = tv_df[col_map[key]].fillna('').apply(lambda x: str(x).split()).tolist()
            tag_lists = [t + c for t, c in zip(tag_lists, col_tokens)]

    for key in ['genres', 'genre', 'created_by', 'production_companies', 'networks', 'keywords', 'cast']:
        if key in col_map:
            col_tokens = clean_list_col(tv_df[col_map[key]]).tolist()
            tag_lists = [t + c for t, c in zip(tag_lists, col_tokens)]

    genre_col = col_map.get('genres') or col_map.get('genre')
    raw_genres = clean_list_col(tv_df[genre_col], remove_spaces=False).tolist() if genre_col else [[] for _ in range(len(tv_df))]

    creator_col = col_map.get('created_by') or col_map.get('networks')
    raw_creators = [
        (c[0] if c else "Unknown")
        for c in (clean_list_col(tv_df[creator_col], remove_spaces=False).tolist() if creator_col else [[] for _ in range(len(tv_df))])
    ]

    date_col = col_map.get('first_air_date') or col_map.get('release_date')
    years = pd.to_datetime(tv_df[date_col], errors='coerce').dt.year if date_col else np.nan

    lang_col = col_map.get('original_language')
    langs = tv_df[lang_col].fillna('en').astype(str).str.upper() if lang_col else 'EN'

    runtime_col = col_map.get('episode_run_time') or col_map.get('runtime')
    runtimes = pd.to_numeric(tv_df[runtime_col].astype(str).str.extract(r'(\d+)')[0], errors='coerce') if runtime_col else np.nan

    return pd.DataFrame({
        'id': tv_df[id_col].values if id_col else range(100000, 100000 + len(tv_df)),
        'title': tv_df[title_col].values,
        'type': 'TV Series',
        'genres_list': raw_genres,
        'creator': raw_creators,
        'language': langs,
        'year': years,
        'rating': pd.to_numeric(tv_df[col_map['vote_average']], errors='coerce') if 'vote_average' in col_map else np.nan,
        'vote_count': pd.to_numeric(tv_df[col_map['vote_count']], errors='coerce') if 'vote_count' in col_map else np.nan,
        'popularity': pd.to_numeric(tv_df[col_map['popularity']], errors='coerce') if 'popularity' in col_map else np.nan,
        'runtime': runtimes,
        'budget': np.nan,
        'revenue': np.nan,
        'tags': [" ".join(tokens) for tokens in tag_lists]
    })

def main():
    df_movies = prepare_movies()
    df_tv = prepare_tv_series(top_k=6000)

    combined_df = pd.concat([df_movies, df_tv], ignore_index=True)
    combined_df.drop_duplicates(subset=['title', 'type'], inplace=True)
    combined_df.reset_index(drop=True, inplace=True)

    print(f"3. Stemming {len(combined_df)} total titles...")
    combined_df['tags'] = combined_df['tags'].apply(stem_text)
    combined_df['display_title'] = combined_df['title'] + " (" + combined_df['type'] + ")"

    print("4. Vectorizing with TF-IDF...")
    tfidf = TfidfVectorizer(max_features=8000, stop_words='english')
    vectors = tfidf.fit_transform(combined_df['tags'])

    combined_df.to_pickle('media_df.pkl')
    save_npz('vectors.npz', vectors)
    with open('vocab.pkl', 'wb') as f:
        pickle.dump(tfidf.get_feature_names_out(), f)

    print("Success! Saved 'media_df.pkl', 'vectors.npz', and 'vocab.pkl'.")

if __name__ == "__main__":
    main()