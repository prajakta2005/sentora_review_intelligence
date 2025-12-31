import pandas as pd
import os

FILE_PATH = "data/amazon_reviews_multi.csv"  

if not os.path.exists(FILE_PATH):
    print(f"File not found! Please check path: {FILE_PATH}")
    print("Files in current directory:", os.listdir('.'))
    print("Files in data folder (if exists):", os.listdir('data') if os.path.exists('data') else "No data folder")
    exit()

print("Loading big dataset...")
df = pd.read_csv(FILE_PATH, low_memory=False)  # low_memory helps with big files

print("\n🎉 Dataset loaded successfully!")
print("Shape (rows, columns):", df.shape)
print("\nColumns present:", df.columns.tolist())

# Show first few rows of important columns (if they exist)
important_cols = ['reviewText', 'overall', 'reviewTime', 'asin', 'summary', 
                  'reviewerID', 'rating', 'date', 'product_id', 'text']  # variations

existing_important = [col for col in important_cols if col in df.columns]

if existing_important:
    print("\nFirst 5 rows of key columns:")
    print(df[existing_important].head(5).to_string(index=False))
else:
    print("\nNo obvious review/rating columns found — showing first 5 rows of everything:")
    print(df.head(5))

# Basic stats
if 'overall' in df.columns or 'rating' in df.columns:
    rating_col = 'overall' if 'overall' in df.columns else 'rating'
    print("\nRating distribution (%):")
    print(df[rating_col].value_counts(normalize=True).mul(100).round(1).astype(str) + '%')

if 'reviewTime' in df.columns or 'date' in df.columns:
    time_col = 'reviewTime' if 'reviewTime' in df.columns else 'date'
    print("\nTrying to see date range...")
    try:
        df[time_col] = pd.to_datetime(df[time_col], errors='coerce', infer_datetime_format=True)
        print("Earliest date:", df[time_col].min().date())
        print("Latest date:", df[time_col].max().date())
    except:
        print("Date column exists but couldn't parse — sample values:")
        print(df[time_col].head(5))

print("\nMemory usage:", df.memory_usage(deep=True).sum() / 1024**2, "MB")