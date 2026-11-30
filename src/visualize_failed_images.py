
import cv2
import random
import matplotlib.pyplot as plt

from pathlib import Path

# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ANALYSIS_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "detection_failure_analysis"
)

ORIGINAL_DIR = ANALYSIS_DIR / "original_failed"
CLAHE_DIR = ANALYSIS_DIR / "clahe_failed"
BOTH_DIR = ANALYSIS_DIR / "both_failed"

OUTPUT_DIR = ANALYSIS_DIR / "visualizations"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FOCUS_LETTERS = ["O", "S", "A", "N", "Q"]

IMAGES_PER_CATEGORY = 18
COLUMNS = 6

RANDOM_SEED = 42

random.seed(RANDOM_SEED)


# ==========================================
# LOAD IMAGES
# ==========================================

def get_images(folder, letter):

    letter_folder = folder / letter

    if not letter_folder.exists():
        return []

    images = []

    for path in letter_folder.iterdir():

        if path.suffix.lower() in [
            ".jpg", ".jpeg", ".png", ".bmp"
        ]:
            images.append(path)

    images.sort()

    random.shuffle(images)

    return images[:IMAGES_PER_CATEGORY]


# ==========================================
# CREATE CONTACT SHEET
# ==========================================

def create_contact_sheet(letter):

    categories = [
        ("Original Failed", ORIGINAL_DIR),
        ("CLAHE Failed", CLAHE_DIR),
        ("Both Failed", BOTH_DIR)
    ]

    rows = len(categories)
    cols = COLUMNS

    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(18, 10)
    )

    fig.suptitle(
        f"ASL Letter {letter} - Detection Failure Analysis",
        fontsize=18,
        fontweight="bold"
    )

    for row_index, (category_name, folder) in enumerate(categories):

        images = get_images(folder, letter)

        print(
            f"{letter} | {category_name}: "
            f"{len(images)} images"
        )

        for col_index in range(cols):

            ax = axes[row_index, col_index]

            ax.axis("off")

            if col_index == 0:

                ax.set_ylabel(
                    category_name,
                    fontsize=11,
                    fontweight="bold",
                    rotation=90,
                    labelpad=15
                )

            if col_index >= len(images):
                continue

            image_path = images[col_index]

            image = cv2.imread(str(image_path))

            if image is None:
                continue

            image = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )

            ax.imshow(image)

            ax.set_title(
                image_path.name[:18],
                fontsize=7
            )

    plt.tight_layout(rect=[0, 0, 1, 0.94])

    output_path = OUTPUT_DIR / f"{letter}_failure_analysis.jpg"

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {output_path}")


# ==========================================
# MAIN
# ==========================================

def main():

    print("\nStarting Visual Failure Analysis...\n")

    for letter in FOCUS_LETTERS:

        print(f"\nProcessing Letter: {letter}")

        create_contact_sheet(letter)

    print("\n===================================")
    print("VISUAL ANALYSIS COMPLETED!")
    print("===================================")

    print(f"\nOutput folder: {OUTPUT_DIR}")

    print("\nGenerated contact sheets:")

    for letter in FOCUS_LETTERS:

        print(f"{letter}_failure_analysis.jpg")


if __name__ == "__main__":

    main()
