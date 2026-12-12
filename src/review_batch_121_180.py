
import pandas as pd

file = "data/interim/manual_review_analysis.csv"
df = pd.read_csv(file)

possible = df[
    df["review_status"] == "POSSIBLE_SMARTPHONE"
].copy()

start = 180

batch = possible.iloc[start:]

print("PRODUCTS 181 TO END")
print("Total possible smartphones:", len(possible))
print("Remaining products:", len(batch))

batch.to_csv(
    "data/interim/possible_smartphones_181_to_end.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nSaved: data/interim/possible_smartphones_181_to_end.csv")
