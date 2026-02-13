"""
Data preparation for Bollywood GPT training.
Reads from two Bollywood movie datasets and produces:
1. bollywood_names.txt - movie titles + actor names (one per line, for makemore)
2. bollywood_corpus.txt - structured text (for nanoGPT chatbot training)
"""
import csv
import os

DATA_DIR = "/home/opc/bollywood-gpt/data"
os.makedirs(DATA_DIR, exist_ok=True)

# ─── Collect data from both datasets ───

movies = []  # list of dicts: {title, year, genre, cast, director}

# Dataset 1: BollywoodMovieDetail (2001-2014, 1284 movies)
with open("/home/opc/bollywood-data/BollywoodMovieDetail.csv", "r", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        actors = [a.strip() for a in row["actors"].split("|") if a.strip() and a.strip() != "N/A"]
        movies.append({
            "title": row["title"].strip(),
            "year": row["releaseYear"].strip(),
            "genre": " ".join(g.strip() for g in row["genre"].split("|") if g.strip()),
            "cast": actors,
            "director": row["directors"].strip(),
        })

# Dataset 2: IMDB (1951-2023, 2199 movies)
with open("/home/opc/bollywood-data-2/IMDB-Movie-Dataset(2023-1951).csv", "r", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        actors = [a.strip() for a in row["cast"].split(",") if a.strip()]
        title = row["movie_name"].strip()
        # Skip duplicates (by title)
        if any(m["title"].lower() == title.lower() for m in movies):
            continue
        movies.append({
            "title": title,
            "year": row["year"].strip(),
            "genre": row["genre"].strip().replace(",", " "),
            "cast": actors,
            "director": row["director"].strip(),
        })

# Collect actor names from actor ranking file
actor_names = set()
with open("/home/opc/bollywood-data/BollywoodActorRanking.csv", "r", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        actor_names.add(row["actorName"].strip())

# Also collect all actor names from movies
for m in movies:
    for a in m["cast"]:
        actor_names.add(a)

print(f"Total unique movies: {len(movies)}")
print(f"Total unique actors: {len(actor_names)}")

# ─── File 1: Names for makemore (character-level) ───
# One name per line - mix of movie titles and actor names
names = set()
for m in movies:
    names.add(m["title"])
for a in actor_names:
    names.add(a)

names = sorted(names)
names_file = os.path.join(DATA_DIR, "bollywood_names.txt")
with open(names_file, "w", encoding="utf-8") as f:
    for name in names:
        f.write(name + "\n")
print(f"\nWrote {len(names)} names to {names_file}")

# ─── File 2: Structured corpus for nanoGPT ───
# Each movie becomes a structured text block the model can learn from
corpus_lines = []
for m in movies:
    cast_str = ", ".join(m["cast"][:4])  # top 4 actors
    line = f'Movie: {m["title"]} | Year: {m["year"]} | Genre: {m["genre"]} | Cast: {cast_str} | Director: {m["director"]}'
    corpus_lines.append(line)

corpus_file = os.path.join(DATA_DIR, "bollywood_corpus.txt")
with open(corpus_file, "w", encoding="utf-8") as f:
    f.write("\n".join(corpus_lines))
print(f"Wrote {len(corpus_lines)} movie entries to {corpus_file}")

# ─── Stats ───
all_text = "\n".join(corpus_lines)
unique_chars = sorted(set(all_text))
print(f"\nCorpus size: {len(all_text)} characters")
print(f"Unique characters: {len(unique_chars)}")
print(f"Character set: {''.join(unique_chars[:50])}...")

# Show sample entries
print("\n=== Sample names (for makemore) ===")
for name in names[:10]:
    print(f"  {name}")

print("\n=== Sample corpus entries (for nanoGPT) ===")
for line in corpus_lines[:5]:
    print(f"  {line}")
