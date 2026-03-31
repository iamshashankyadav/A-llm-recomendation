import os
import time
import pandas as pd
from datasets import load_dataset

# ==============================
# CONFIG
# ==============================
FILES = [
    "spotify_songs.csv",
    "spotify_songs_genre_matched_renamed.csv",
    "uri_hf_playcount.csv"
]

SAVE_DIR = "data"
os.makedirs(SAVE_DIR, exist_ok=True)

# ==============================
# DOWNLOAD FUNCTION
# ==============================
def download_file(file):
    save_path = os.path.join(SAVE_DIR, file)

    # Skip if already exists
    if os.path.exists(save_path):
        print(f"⏩ Skipping {file}, already exists")
        return pd.read_csv(save_path)

    for attempt in range(3):
        try:
            print(f"\n📥 Downloading {file} (attempt {attempt+1})...")

            dataset = load_dataset(
                "csv",
                data_files=f"hf://datasets/ConquestAce/spotify-songs/{file}"
            )

            df = dataset['train'].to_pandas()

            # Basic cleaning
            df.drop_duplicates(inplace=True)
            df.dropna(how='all', inplace=True)

            df.to_csv(save_path, index=False)

            print(f"✅ Saved {file} | Shape: {df.shape}")
            print(f"📌 Columns: {list(df.columns)}")

            time.sleep(5)
            return df

        except Exception as e:
            print(f"❌ Error: {e}")
            if attempt < 2:
                print("Retrying in 10 seconds...")
                time.sleep(10)
            else:
                print(f"❌ Failed {file}")
                return None

# ==============================
# DOWNLOAD ALL FILES
# ==============================
dataframes = {}
for file in FILES:
    df = download_file(file)
    if df is not None:
        dataframes[file] = df

# ==============================
# BUILD INTERACTION DATASET (CF)
# ==============================
def build_interactions(df):
    print("\n🔧 Building CF interaction dataset...")

    # Try to detect column names dynamically
    cols = df.columns

    user_col = None
    item_col = None

    for c in cols:
        if "user" in c.lower():
            user_col = c
        if "uri" in c.lower() or "track" in c.lower():
            item_col = c

    if user_col is None or item_col is None:
        raise Exception("❌ Could not detect user/item columns")

    interactions = df[[user_col, item_col]].copy()
    interactions.columns = ["user_id", "song_id"]

    # Implicit feedback
    interactions["interaction"] = 1

    interactions.drop_duplicates(inplace=True)

    print(f"✅ Interactions: {interactions.shape}")
    return interactions

# ==============================
# BUILD TEXT DATASET (SBERT)
# ==============================
def build_song_text(df):
    print("\n🔧 Building text dataset for SBERT...")

    required_cols = df.columns

    # Safe extraction
    def safe_col(name_list):
        for n in name_list:
            for c in required_cols:
                if n in c.lower():
                    return c
        return None

    track_col = safe_col(["track_name", "song"])
    artist_col = safe_col(["artist"])
    genre_col = safe_col(["genre"])
    album_col = safe_col(["album"])

    if track_col is None:
        raise Exception("❌ No track name column found")

    df["song_id"] = df[track_col].astype(str)

    df["text"] = (
        "Song: " + df[track_col].astype(str) +
        " | Artist: " + df.get(artist_col, "").astype(str) +
        " | Genre: " + df.get(genre_col, "").astype(str) +
        " | Album: " + df.get(album_col, "").astype(str)
    )

    text_df = df[["song_id", "text"]].drop_duplicates()

    print(f"✅ Text dataset: {text_df.shape}")
    return text_df

# ==============================
# PROCESS DATA
# ==============================

# 1. Interaction dataset
if "uri_hf_playcount.csv" in dataframes:
    interactions = build_interactions(dataframes["uri_hf_playcount.csv"])
    interactions.to_csv(os.path.join(SAVE_DIR, "interactions.csv"), index=False)

# 2. Text dataset
song_source = None
for key in dataframes:
    if "spotify_songs" in key:
        song_source = dataframes[key]
        break

if song_source is not None:
    text_data = build_song_text(song_source)
    text_data.to_csv(os.path.join(SAVE_DIR, "song_text.csv"), index=False)

# ==============================
# OPTIONAL: BUILD SEQUENCES (FOR SASRec)
# ==============================
def build_sequences(interactions):
    print("\n🔧 Building user sequences...")

    interactions = interactions.sort_values(by="user_id")

    sequences = interactions.groupby("user_id")["song_id"].apply(list).reset_index()
    sequences.columns = ["user_id", "sequence"]

    print(f"✅ Sequences: {sequences.shape}")
    return sequences

if 'interactions' in locals():
    sequences = build_sequences(interactions)
    sequences.to_csv(os.path.join(SAVE_DIR, "sequences.csv"), index=False)

print("\n🎉 DATA PREPARATION COMPLETE!")