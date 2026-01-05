import pandas as pd
from sentence_transformers import SentenceTransformer
import hdbscan
import numpy as np
from sklearn.metrics.pairwise import cosine_distances  # for later inspection

print("=== Review Intelligence - First Clustering Attempt ===\n")

# 1. Load our gentle cleaned data
FILE = "data/cleaned_reviews_gentle_v2.csv"
df = pd.read_csv(FILE)
print(f"Loaded {len(df)} reviews from {df['product_id'].nunique()} products\n")

# 2. Very light text cleaning (we keep almost everything)
def simple_clean(text):
    if pd.isna(text):
        return ""
    text = str(text).lower().strip()
    # Remove multiple spaces
    text = ' '.join(text.split())
    return text

print("Cleaning text lightly...")
df['clean_text'] = df['review_text'].apply(simple_clean)

# Remove any remaining empty after cleaning (very few)
df = df[df['clean_text'].str.len() > 5].copy()
print(f"After light cleaning: {len(df)} reviews remain\n")

# 3. Load small & fast sentence embedding model
print("Loading embedding model (all-MiniLM-L6-v2) ... ~80MB, first time takes longer")
model = SentenceTransformer('all-MiniLM-L6-v2')
print("Model loaded!\n")

# 4. Generate embeddings
print("Generating embeddings... (this might take 20–90 seconds)")
embeddings = model.encode(
    df['clean_text'].tolist(),
    show_progress_bar=True,
    batch_size=32
)
print(f"Embeddings shape: {embeddings.shape}\n")

# 5. Clustering with HDBSCAN (very good for reviews — handles noise/outliers)
print("Running HDBSCAN clustering...")
clusterer = hdbscan.HDBSCAN(
    min_cluster_size=10,        # at least 10 similar reviews to form a cluster
    min_samples=5,
    cluster_selection_epsilon=0.5,
    metric='euclidean'
)

labels = clusterer.fit_predict(embeddings)

df['cluster'] = labels

n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
n_noise = list(labels).count(-1)

print(f"Found {n_clusters} clusters + {n_noise} noise points\n")

# 6. Show summary of clusters
print("Cluster sizes:")
cluster_sizes = df['cluster'].value_counts().sort_index()
print(cluster_sizes)

# Show top 3 biggest clusters with sample reviews
for cluster_id in cluster_sizes.index[:3]:
    if cluster_id == -1:
        continue
    print(f"\n=== Cluster {cluster_id} ({cluster_sizes[cluster_id]} reviews) ===")
    samples = df[df['cluster'] == cluster_id][['clean_text', 'rating']].sample(min(5, cluster_sizes[cluster_id]))
    for i, row in samples.iterrows():
        print(f"  - {row['clean_text'][:180]}... (rating: {row['rating']})")

# Optional: Save result
df.to_csv("data/reviews_with_first_clusters.csv", index=False)
print("\nSaved results with cluster labels → data/reviews_with_first_clusters.csv")