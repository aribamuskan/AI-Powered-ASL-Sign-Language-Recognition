
import pandas as pd
import matplotlib.pyplot as plt
import cv2
import math

from pathlib import Path


# ==========================================
# PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

MAPPING_FILE = (
    ROOT / "dataset" / "processed" /
    "final_evaluation" / "prediction_image_mapping.csv"
)

OUTPUT_DIR = (
    ROOT / "dataset" / "processed" /
    "final_evaluation" / "gesture_comparison"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# CONTACT SHEET FUNCTION
# ==========================================

def create_sheet(data, title, filename):

    if data.empty:
        print("No images found:", title)
        return

    data = data.head(20)

    columns = 4
    rows = math.ceil(len(data) / columns)

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(14, rows * 3.5)
    )

    axes = axes.flatten()

    for i, (_, row) in enumerate(data.iterrows()):

        image_path = ROOT / row["image_path"]

        image = cv2.imread(str(image_path))

        if image is None:
            axes[i].set_title("Image not found")
            axes[i].axis("off")
            continue

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        axes[i].imshow(image)

        confidence = row["confidence"] * 100

        axes[i].set_title(
            f"Actual: {row['actual_label']}\n"
            f"Predicted: {row['predicted_label']}\n"
            f"Confidence: {confidence:.1f}%",
            fontsize=10
        )

        axes[i].axis("off")

    for i in range(len(data), len(axes)):
        axes[i].axis("off")

    fig.suptitle(
        title,
        fontsize=16,
        fontweight="bold"
    )

    plt.tight_layout()

    output_path = OUTPUT_DIR / filename

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", output_path)


# ==========================================
# MAIN
# ==========================================

def main():

    print("\n========== GESTURE COMPARISON ==========")

    df = pd.read_csv(MAPPING_FILE)

    # 1. Correct S predictions
    correct_s = df[
        (df["actual_label"] == "S") &
        (df["predicted_label"] == "S")
    ]

    # 2. Incorrect S predictions
    wrong_s = df[
        (df["actual_label"] == "S") &
        (df["predicted_label"] == "A")
    ]

    # 3. Correct A predictions
    correct_a = df[
        (df["actual_label"] == "A") &
        (df["predicted_label"] == "A")
    ]

    print("Correct S:", len(correct_s))
    print("S predicted as A:", len(wrong_s))
    print("Correct A:", len(correct_a))

    # Generate three sheets

    create_sheet(
        correct_s,
        "CORRECT S GESTURES",
        "correct_S.jpg"
    )

    create_sheet(
        wrong_s,
        "ACTUAL S PREDICTED AS A",
        "wrong_S_predicted_A.jpg"
    )

    create_sheet(
        correct_a,
        "CORRECT A GESTURES",
        "correct_A.jpg"
    )

    print("\nComparison completed!")

    print("Output folder:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
