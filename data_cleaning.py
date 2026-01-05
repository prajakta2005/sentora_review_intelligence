# 06_data_cleaning_gentle_v2.py
import pandas as pd

# === PATHS ===
INPUT_FILE = "data/amazon_reviews_multi.csv"          # your original file
OUTPUT_CLEAN_FILE = "data/cleaned_reviews_gentle_v2.csv"

print("Loading original dataset...")
df = pd.read_csv(INPUT_FILE, low_memory=False)

print(f"Original rows: {len(df)}")

# 1. Rename columns nicely
df = df.rename(columns={
    'asins': 'product_id',
    'name': 'product_name',
    'reviews.text': 'review_text',
    'reviews.rating': 'rating',
    'reviews.date': 'date',
    'reviews.title': 'title'
})

# 2. Convert date (ignore errors)
df['date'] = pd.to_datetime(df['date'], errors='coerce')

# 3. Keep only rows that have some review text
df = df.dropna(subset=['review_text'])
print(f"After removing completely empty text: {len(df)} rows")

# 4. Optional: Quick check how many are very short (for learning)
short_mask = df['review_text'].str.strip().str.len() <= 15
print(f"Very short reviews (≤15 chars): {short_mask.sum()} rows ({short_mask.mean()*100:.1f}%)")

# We will KEEP them anyway :)

# 5. Add year-month column (NaN dates will stay NaN — that's fine)
df['year_month'] = df['date'].dt.to_period('M')

# 6. Keep only useful columns
keep_cols = ['product_id', 'product_name', 'review_text', 'rating', 'date', 'year_month', 'title']
df = df[keep_cols]

# 7. Gentle filter: products with at least 20 reviews
product_counts = df['product_id'].value_counts()
good_products = product_counts[product_counts >= 20].index

df_clean = df[df['product_id'].isin(good_products)].copy()

print(f"\nFinal rows (after keeping products ≥20 reviews): {len(df_clean)}")
print(f"Number of products remaining: {len(good_products)}")
print("\nReview counts by product:")
print(df_clean['product_id'].value_counts().head(10))

# Show top product's name for reference
if len(df_clean) > 0:
    top_id = df_clean['product_id'].value_counts().index[0]
    top_name = df_clean[df_clean['product_id'] == top_id]['product_name'].iloc[0]
    print(f"\nTop product: {top_id} → {top_name[:120]}...")

# Save!
df_clean.to_csv(OUTPUT_CLEAN_FILE, index=False)
print(f"\nSaved gentle cleaned version → {OUTPUT_CLEAN_FILE}")