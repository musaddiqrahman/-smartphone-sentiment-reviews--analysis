from pathlib import Path
import pyarrow.parquet as pq
import pandas as pd
import json

folder = Path("data/raw/raw_meta_Cell_Phones_and_Accessories")

results = []

# Words indicating smartphone products
smartphone_words = [
    "smartphone",
    "smart phone",
    "android phone",
    "iphone",
    "galaxy",
    "pixel phone",
    "oneplus",
    "redmi",
    "xiaomi phone",
    "huawei phone",
    "motorola phone"
]

# Clear accessory products
accessory_words = [
    "phone case",
    "cell phone case",
    "protective case",
    "screen protector",
    "phone cover",
    "phone charger",
    "charging cable",
    "phone holder",
    "car mount",
    "phone stand",
    "replacement battery",
    "phone skin"
]

for file in sorted(folder.glob("*.parquet")):

    print("Checking:", file.name)

    parquet_file = pq.ParquetFile(file)

    for batch in parquet_file.iter_batches(
        batch_size=5000,
        columns=["categories", "title", "details", "parent_asin"]
    ):

        for row in batch.to_pylist():

            categories = row["categories"] or []

            if "Cell Phones" not in categories:
                continue

            title = str(row["title"] or "")
            title_lower = title.lower()

            details = row["details"]

            if isinstance(details, str):
                try:
                    details = json.loads(details)
                except:
                    details = {}

            if not isinstance(details, dict):
                details = {}

            brand = details.get("Brand", "")
            model = details.get("Model Name", "")
            os_name = details.get("Operating System", "")
            os_value = details.get("OS", "")
            form = details.get("Form Factor", "")

            brand = str(brand or "")
            model = str(model or "")
            os_name = str(os_name or "")
            os_value = str(os_value or "")
            form = str(form or "")

            combined_os = (os_name + " " + os_value).lower()
            combined_info = (
                title_lower + " " +
                brand.lower() + " " +
                model.lower() + " " +
                combined_os + " " +
                form.lower()
            )

            # Smartphone indicators
            title_indicator = any(
                word in title_lower
                for word in smartphone_words
            )

            os_indicator = any(
                word in combined_os
                for word in [
                    "android",
                    "ios",
                    "iphone os",
                    "oxygenos",
                    "miui",
                    "windows phone",
                    "palm os"
                ]
            )

            form_indicator = any(
                word in form.lower()
                for word in [
                    "smartphone",
                    "smart phone",
                    "touchscreen",
                    "touch screen",
                    "foldable screen"
                ]
            )

            # Accessory indicators
            accessory_indicator = any(
                word in title_lower
                for word in accessory_words
            )

            # Determine candidate status
            if accessory_indicator and not (
                title_indicator or os_indicator or form_indicator
            ):
                decision = "EXCLUDE"
                reason = "Accessory product"

            elif os_indicator or form_indicator:
                decision = "LIKELY_SMARTPHONE"
                reason = "Operating system or form factor evidence"

            elif title_indicator:
                decision = "REVIEW"
                reason = "Smartphone keyword in title"

            else:
                decision = "REVIEW"
                reason = "Insufficient evidence"

            results.append({
                "parent_asin": row["parent_asin"],
                "title": title,
                "brand": brand,
                "model": model,
                "operating_system": os_name,
                "os": os_value,
                "form_factor": form,
                "decision": decision,
                "reason": reason
            })


# Create DataFrame
df = pd.DataFrame(results)

# Save output
output_folder = Path("data/interim")
output_folder.mkdir(exist_ok=True)

output_file = output_folder / "smartphone_candidate_report.csv"

df.to_csv(output_file, index=False, encoding="utf-8-sig")

print("\n========== RESULTS ==========")

print("Total Cell Phone Products:", len(df))

print("\nDecision Counts:")
print(df["decision"].value_counts())

print("\nSaved file:")
print(output_file)