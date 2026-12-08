from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="My Data Quest", layout="wide")

# 1. THE QUESTION
st.title("Does music genre affect the number of streams?")
st.caption("By Misk · Dataset: Music Tracks")

# 2. LOAD THE DATA
@st.cache_data
def load_data():
    csv_path = Path(__file__).resolve().parent / "music_tracks.csv"
    return pd.read_csv(csv_path)

df = load_data()
with st.expander("Peek at the raw data"):
    st.dataframe(df.head(20))
    st.write("Column types and non-missing counts:")
    st.dataframe(df.dtypes.astype(str).rename("type").to_frame().join(df.count().rename("non-missing")))
    st.write("Missing values:", df.isna().sum())

# 3. CLEAN IT
clean = df.copy()
# Trim text and standardize genre labels.
text_columns = clean.select_dtypes(include=["object", "string"]).columns
clean[text_columns] = clean[text_columns].apply(lambda column: column.str.strip())
if "genre" in clean.columns:
    clean["genre"] = clean["genre"].str.title()

# Parse date-like columns if present, including the dataset's year-only field.
date_columns = [column for column in clean.columns if "date" in column.lower()]
for column in date_columns:
    clean[column] = pd.to_datetime(clean[column], errors="coerce")
if "release_year" in clean.columns:
    clean["release_year"] = pd.to_datetime(
        clean["release_year"].astype("string"), format="%Y", errors="coerce"
    ).dt.year

# Turn impossible measurements into missing values so they can be filled consistently.
for column in ("duration_sec", "streams_millions", "bpm"):
    if column in clean.columns:
        clean.loc[clean[column] <= 0, column] = float("nan")
for column in ("danceability", "energy", "acousticness"):
    if column in clean.columns:
        clean.loc[~clean[column].between(0, 1), column] = float("nan")

# Fill missing measurements with medians and text with the most common value.
for column in clean.columns:
    if clean[column].isna().any():
        if pd.api.types.is_numeric_dtype(clean[column]):
            clean[column] = clean[column].fillna(clean[column].median())
        else:
            modes = clean[column].mode(dropna=True)
            if not modes.empty:
                clean[column] = clean[column].fillna(modes.iloc[0])

clean = clean.drop_duplicates()
st.header("What I cleaned")
st.write(
    "A few tracks were missing duration or stream counts. I filled anything missing  "
    "values with each column's median, removed extra spaces from text, standardized "
    "genre names, analyzed date columns, and removed duplicate rows. "
    "I also fixed impossible durations, stream counts, or BPM values and "
    "audio scores outside 0–1 as missing before filling them."
)

# 4. CHARTS (at least 3)
st.header("What the data shows")
col1, col2 = st.columns(2)
with col1:
    st.subheader("Average streams by release year")
    yearly_streams = clean.groupby("release_year")["streams_millions"].mean().sort_index()
    st.line_chart(yearly_streams)
with col2:
    st.subheader("Average streams by genre")
    genre_streams = clean.groupby("genre")["streams_millions"].mean().sort_values(ascending=False)
    st.bar_chart(genre_streams)

col3, col4 = st.columns(2)
with col3:
    st.subheader("Track duration vs. streams")
    st.scatter_chart(clean, x="duration_sec", y="streams_millions", color="genre")

with col4:
    st.subheader("Track releases by year (area chart)")
    release_counts = clean.groupby("release_year")["track_id"].count().sort_index()
    st.area_chart(release_counts)

# 5. THE ANSWER
st.header("The answer")
st.success(
    "In this dataset, EDM tracks averaged 249.6 million streams, compared with 56.2 million "
    "for Acoustic tracks. This shows an association between genre and streams, but does not "
    "prove that genre causes more streams."
)

