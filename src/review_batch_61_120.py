import pandas as pd

file = "data/interim/possible_smartphones_61_120.csv"

df = pd.read_csv(file)

df["final_decision"] = "PENDING"

df["review_notes"] = ""

df.to_csv(
    "data/interim/review_decisions_61_120.csv",
    index=False,
    encoding="utf-8-sig"
)

print("Review file created successfully!")
print("Total products:", len(df))
print("Decision file: data/interim/review_decisions_61_120.csv")