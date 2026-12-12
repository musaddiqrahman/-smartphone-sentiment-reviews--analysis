
import pandas as pd
from pathlib import Path

files = [
    "data/processed/smartphone_reviews_raw.csv",
    "data/processed/smartphone_reviews_clean.csv"
]

for file in files:
    path = Path(file)

    print("\n" + "=" * 60)
    print("FILE:", file)
    print("EXISTS:", path.exists())

    if path.exists():
        df = pd.read_csv(path, nrows=3)

        print("COLUMNS:")
        print(df.columns.tolist())

        print("\nSAMPLE DATA:")
        print(df.head(3).to_string(index=False))
