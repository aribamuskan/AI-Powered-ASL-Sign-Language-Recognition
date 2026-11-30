
import os
import json
import numpy as np
import pandas as pd

# ==========================================
# 1. FILE PATHS
# ==========================================

FEATURE_FILE = "dataset/processed/test_features_conf_0.1.csv"

MAPPING_FILE = (
    "dataset/processed/final_evaluation/"
    "prediction_image_mapping.csv"
)

OUTPUT_DIR = "dataset/processed/final_evaluation/AS_landmark_analysis"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("\n========== A vs S LANDMARK ANALYSIS ==========\n")


# ==========================================
# 2. LOAD DATA
# ==========================================

features_df = pd.read_csv(FEATURE_FILE)
mapping_df = pd.read_csv(MAPPING_FILE)

print("Feature data:", features_df.shape)
print("Mapping data:", mapping_df.shape)

# Verify row alignment
if not features_df["label"].reset_index(drop=True).equals(
    mapping_df["actual_label"].reset_index(drop=True)
):
    raise ValueError("ERROR: Feature and mapping labels do not match!")

print("\nRow alignment verified successfully!")


# ==========================================
# 3. SELECT 63 LANDMARK FEATURES
# ==========================================

feature_columns = [
    col for col in features_df.columns
    if col.startswith("feature_")
]

if len(feature_columns) != 63:
    raise ValueError(
        f"Expected 63 features, found {len(feature_columns)}"
    )

# Combine features and predictions
data = pd.concat(
    [
        features_df.reset_index(drop=True),
        mapping_df[
            ["predicted_label", "confidence", "correct"]
        ].reset_index(drop=True)
    ],
    axis=1
)

print("\nTotal landmark features:", len(feature_columns))


# ==========================================
# 4. SELECT A AND S SAMPLES
# ==========================================

AS_data = data[data["label"].isin(["A", "S"])].copy()

print("\nA and S sample counts:")
print(AS_data["label"].value_counts())


# ==========================================
# 5. CALCULATE CLASS STATISTICS
# ==========================================

class_statistics = AS_data.groupby("label")[
    feature_columns
].agg(["mean", "std", "median"])

class_statistics.to_csv(
    os.path.join(OUTPUT_DIR, "AS_class_statistics.csv")
)

print("\nClass statistics saved.")


# ==========================================
# 6. COMPARE A AND S MEAN LANDMARKS
# ==========================================

A_data = AS_data[AS_data["label"] == "A"]
S_data = AS_data[AS_data["label"] == "S"]

A_mean = A_data[feature_columns].mean()
S_mean = S_data[feature_columns].mean()

comparison = pd.DataFrame({
    "feature": feature_columns,
    "A_mean": A_mean.values,
    "S_mean": S_mean.values,
    "absolute_difference": np.abs(
        A_mean.values - S_mean.values
    )
})

comparison = comparison.sort_values(
    "absolute_difference",
    ascending=False
)

comparison.to_csv(
    os.path.join(OUTPUT_DIR, "AS_feature_comparison.csv"),
    index=False
)

print("\nTop 15 features with largest mean differences:")

print(comparison.head(15).to_string(index=False))


# ==========================================
# 7. ANALYZE PREDICTION GROUPS
# ==========================================

groups = {
    "Correct_A": AS_data[
        (AS_data["label"] == "A") &
        (AS_data["predicted_label"] == "A")
    ],

    "A_predicted_as_T": AS_data[
        (AS_data["label"] == "A") &
        (AS_data["predicted_label"] == "T")
    ],

    "A_predicted_as_G": AS_data[
        (AS_data["label"] == "A") &
        (AS_data["predicted_label"] == "G")
    ],

    "Correct_S": AS_data[
        (AS_data["label"] == "S") &
        (AS_data["predicted_label"] == "S")
    ],

    "S_predicted_as_A": AS_data[
        (AS_data["label"] == "S") &
        (AS_data["predicted_label"] == "A")
    ]
}

group_summary = []

for group_name, group in groups.items():

    group_summary.append({
        "group": group_name,
        "sample_count": len(group),
        "average_confidence": (
            round(group["confidence"].mean(), 4)
            if len(group) > 0 else None
        )
    })

    print(
        f"{group_name}: {len(group)} samples"
    )

group_summary_df = pd.DataFrame(group_summary)

group_summary_df.to_csv(
    os.path.join(OUTPUT_DIR, "AS_prediction_group_summary.csv"),
    index=False
)


# ==========================================
# 8. COMPARE CORRECT AND INCORRECT S GESTURES
# ==========================================

correct_S = groups["Correct_S"]
wrong_S = groups["S_predicted_as_A"]

if len(correct_S) > 0 and len(wrong_S) > 0:

    correct_S_mean = correct_S[feature_columns].mean()
    wrong_S_mean = wrong_S[feature_columns].mean()

    S_comparison = pd.DataFrame({
        "feature": feature_columns,
        "correct_S_mean": correct_S_mean.values,
        "wrong_S_mean": wrong_S_mean.values,
        "absolute_difference": np.abs(
            correct_S_mean.values - wrong_S_mean.values
        )
    })

    S_comparison = S_comparison.sort_values(
        "absolute_difference",
        ascending=False
    )

    S_comparison.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "correct_S_vs_misclassified_S.csv"
        ),
        index=False
    )

    print("\nTop 15 differences: Correct S vs Misclassified S")

    print(S_comparison.head(15).to_string(index=False))


# ==========================================
# 9. SAVE JSON REPORT
# ==========================================

report = {
    "total_test_samples": int(len(data)),
    "total_AS_samples": int(len(AS_data)),
    "A_samples": int(len(A_data)),
    "S_samples": int(len(S_data)),
    "feature_count": int(len(feature_columns)),
    "prediction_groups": {
        name: int(len(group))
        for name, group in groups.items()
    },
    "analysis_note": (
        "This analysis compares normalized hand landmark "
        "features. Feature differences alone do not prove "
        "which anatomical landmark causes classification errors."
    )
}

with open(
    os.path.join(OUTPUT_DIR, "AS_analysis_report.json"),
    "w"
) as file:
    json.dump(report, file, indent=4)


# ==========================================
# 10. COMPLETION
# ==========================================

print("\n======================================")
print("A vs S ANALYSIS COMPLETED!")
print("======================================")

print("\nOutput folder:")
print(os.path.abspath(OUTPUT_DIR))

print("\nGenerated files:")
print("1. AS_class_statistics.csv")
print("2. AS_feature_comparison.csv")
print("3. AS_prediction_group_summary.csv")
print("4. correct_S_vs_misclassified_S.csv")
print("5. AS_analysis_report.json")
