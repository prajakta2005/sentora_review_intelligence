import pandas as pd
import os

# === Update this path if needed ===
FILE_PATH = "data/amazon_reviews_multi.csv"  # or wherever your file is

df = pd.read_csv(FILE_PATH, low_memory=False)

print("Original shape:", df.shape)

# 1. Rename important columns to clean names
df = df.rename(columns={
    'asins': 'product_id',
    'name': 'product_name',
    'reviews.text': 'review_text',
    'reviews.rating': 'rating',
    'reviews.date': 'date',
    'reviews.title': 'title',
    'reviews.doRecommend': 'recommended',
    'reviews.numHelpful': 'num_helpful'
})

# 2. Convert date to datetime (infer format automatically)
df['date'] = pd.to_datetime(df['date'], errors='coerce', infer_datetime_format=True)

# 3. Basic info
print("\nKey columns after renaming:")
print(df[['product_id', 'product_name', 'review_text', 'rating', 'date']].dtypes)

print("\nMissing values in key columns:")
print(df[['product_id', 'product_name', 'review_text', 'rating', 'date']].isnull().sum())

print("\nNumber of unique products (asins):", df['product_id'].nunique())
print("Top 5 most reviewed products:")
print(df['product_id'].value_counts().head(5))

print("\nRating distribution:")
print(df['rating'].value_counts(dropna=False).sort_index())

print("\nDate range:")
print("Earliest:", df['date'].min().date() if pd.notnull(df['date'].min()) else "Cannot parse")
print("Latest:  ", df['date'].max().date() if pd.notnull(df['date'].max()) else "Cannot parse")

# 4. Show 5 real reviews (random sample for variety)
print("\nSample 5 real reviews:")
sample_reviews = df[['product_name', 'rating', 'date', 'review_text']].sample(5, random_state=42)
for i, row in sample_reviews.iterrows():
    print(f"\nReview {i+1}:")
    print(f"Product: {row['product_name'][:80]}...")  # shorten long names
    print(f"Rating: {row['rating']} stars | Date: {row['date'].date() if pd.notnull(row['date']) else 'N/A'}")
    print(f"Text: {row['review_text'][:300]}...\n")  # first 300 chars

# Optional: save the cleaned version for next days
df.to_csv("data/cleaned_reviews.csv", index=False)
print("Saved cleaned version to data/cleaned_reviews.csv")