import pandas as pd

file = "data/interim/manual_review_analysis.csv"

df = pd.read_csv(file)

excluded = df[
    df["review_status"] == "LIKELY_EXCLUDE"
]

print("\nLIKELY EXCLUDE PRODUCTS:")
print(
    excluded[
        ["parent_asin", "title", "operating_system", "os", "form_factor"]
    ].to_string(index=False)
)

print("\nTOTAL:", len(excluded))