
import pandas as pd
from pathlib import Path

input_file = Path("data/interim/smartphone_candidate_report.csv")

df = pd.read_csv(input_file)

def classify(row):
    title = str(row["title"]).lower()
    brand = str(row["brand"]).lower()
    model = str(row["model"]).lower()
    os_name = str(row["operating_system"]).lower()
    os_value = str(row["os"]).lower()
    form = str(row["form_factor"]).lower()

    text = title + " " + brand + " " + model

    # Clearly non-smartphone products
    exclude_words = [
        "ipod",
        "flip phone",
        "feature phone",
        "senior phone",
        "dumb phone",
        "keypad phone",
        "basic phone",
        "phone case",
        "cell phone case",
        "smartphone case",
        "screen protector",
        "phone charger",
        "charging cable",
        "phone holder",
        "phone stand",
        "replacement battery"
    ]

    if any(word in text for word in exclude_words):
        return "EXCLUDE", "Feature phone or accessory"

    # Strong smartphone indicators
    smartphone_words = [
        "smartphone",
        "smart phone",
        "iphone",
        "samsung galaxy",
        "google pixel",
        "moto g",
        "moto x",
        "redmi",
        "oneplus",
        "umidigi",
        "ulefone",
        "oukitel",
        "asus rog phone"
    ]

    if any(word in text for word in smartphone_words):
        return "SMARTPHONE_CANDIDATE", "Strong smartphone title evidence"

    # Operating system supporting evidence
    operating_system = os_name + " " + os_value

    if (
        "android" in operating_system
        or "ios" in operating_system
    ):
        if "phone" in title or "cell phone" in title:
            return "SMARTPHONE_CANDIDATE", "Operating system and phone title"

    # Uncertain products need manual inspection
    return "MANUAL_REVIEW", "Insufficient evidence"


df[["final_decision", "final_reason"]] = df.apply(
    lambda row: pd.Series(classify(row)),
    axis=1
)

output_file = Path("data/interim/validated_smartphone_candidates.csv")
df.to_csv(output_file, index=False, encoding="utf-8-sig")

print("\nFINAL CLASSIFICATION:")
print(df["final_decision"].value_counts())

print("\nSAVED:", output_file)
