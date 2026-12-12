
import pandas as pd

df = pd.read_csv(
    "data/interim/possible_smartphones_181_to_end.csv"
)

batch = df.iloc[700:800].copy()

batch.to_csv(
    "data/interim/possible_smartphones_881_980.csv",
    index=False,
    encoding="utf-8-sig"
)

batch[["parent_asin", "title"]].to_csv(
    "data/interim/batch_881_980.csv",
    index=False,
    encoding="utf-8-sig"
)

print("Batch 881–980 created successfully")
print("Total products:", len(batch))
