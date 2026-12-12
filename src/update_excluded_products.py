
import pandas as pd
import shutil

main_file = "data/interim/validated_smartphone_candidates.csv"
review_file = "data/interim/manual_review_analysis.csv"
backup_file = "data/interim/validated_smartphone_candidates_backup.csv"

# Create backup before changing anything
shutil.copy2(main_file, backup_file)

main_df = pd.read_csv(main_file)
review_df = pd.read_csv(review_file)

# Get the 22 confirmed exclusions
excluded_ids = review_df.loc[
    review_df["review_status"] == "LIKELY_EXCLUDE",
    "parent_asin"
].dropna().unique()

# Update only matching products currently marked MANUAL_REVIEW
mask = (
    main_df["parent_asin"].isin(excluded_ids)
    & (main_df["final_decision"] == "MANUAL_REVIEW")
)

main_df.loc[mask, "final_decision"] = "EXCLUDE"

main_df.to_csv(main_file, index=False, encoding="utf-8-sig")

print("Products updated:", mask.sum())
print("\nUpdated classification:")
print(main_df["final_decision"].value_counts())

print("\nBackup saved:", backup_file)
