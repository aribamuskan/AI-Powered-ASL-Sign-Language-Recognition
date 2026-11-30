import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"

for split in ["train", "test"]:

    file_path = PROCESSED_DIR / f"{split}_features.csv"

    print("\n" + "=" * 45)
    print(f"{split.upper()} FEATURE ANALYSIS")
    print("=" * 45)

    df = pd.read_csv(file_path)

    print("\nTotal extracted samples:", len(df))
    print("Total features:", len(df.columns) - 1)

    print("\nSamples per alphabet:")

    counts = df["label"].value_counts().sort_index()

    print(counts.to_string())

    print("\nMissing values:", df.isnull().sum().sum())

    print("\nFeature statistics:")

    print(df.iloc[:, 1:].describe().round(3))

    print("\nAnalysis completed!")