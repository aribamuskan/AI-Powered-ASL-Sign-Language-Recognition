
import pandas as pd
from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Test predictions file
FILE_PATH = BASE_DIR / "dataset" / "processed" / "final_evaluation" / "test_predictions.csv"

# Load predictions
df = pd.read_csv(FILE_PATH)

print("\n========== CSV COLUMNS ==========")
print(df.columns.tolist())

print("\n========== DATA PREVIEW ==========")
print(df.head())

# Identify actual and predicted label columns
actual_candidates = ["true_label", "actual_label", "true", "actual", "y_true"]
predicted_candidates = ["predicted_label", "predicted", "prediction", "y_pred"]

actual_col = next(
    (col for col in actual_candidates if col in df.columns),
    None
)

predicted_col = next(
    (col for col in predicted_candidates if col in df.columns),
    None
)

if actual_col is None or predicted_col is None:
    print("\nERROR: Actual or predicted label column not found.")
    print("Please check the column names printed above.")
    raise SystemExit

# Find incorrect predictions only
wrong = df[df[actual_col] != df[predicted_col]].copy()

# Count confusion pairs
confusions = (
    wrong.groupby([actual_col, predicted_col])
    .size()
    .reset_index(name="count")
    .sort_values("count", ascending=False)
)

print("\n========== TOP 15 CONFUSION PAIRS ==========")

if confusions.empty:
    print("No incorrect predictions found.")
else:
    print(confusions.head(15).to_string(index=False))

# Save results
output_path = (
    BASE_DIR / "dataset" / "processed" /
    "final_evaluation" / "top_confusion_pairs.csv"
)

confusions.head(15).to_csv(output_path, index=False)

print("\n========== SUMMARY ==========")
print("Total test samples:", len(df))
print("Incorrect predictions:", len(wrong))
print("Correct predictions:", len(df) - len(wrong))

print("\nResults saved at:")
print(output_path)
