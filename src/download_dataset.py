import csv
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset" / "raw"

DATASET_DIR.mkdir(parents=True, exist_ok=True)

DATASET_NAME = "juanjodurillo/asl-hg"

# Download dataset
def download_asl_dataset():

    print("\n" + "=" * 55)
    print("       ASL SIGN LANGUAGE DATASET DOWNLOADER")
    print("=" * 55)

    print("\nDownloading dataset from Hugging Face...")

    dataset = load_dataset(DATASET_NAME)

    print("\nDataset downloaded successfully!")

    print("\nAvailable splits:")
    for split_name, split_data in dataset.items():
        print(f"{split_name}: {len(split_data)} images")

    # Get alphabet class names
    label_names = dataset["train"].features["label"].names

    print("\nAvailable classes:")
    print(label_names)

    # Process training and testing data
    for split_name in ["train", "test"]:

        split_data = dataset[split_name]

        print(f"\nProcessing {split_name} data...")

        metadata_path = DATASET_DIR / f"{split_name}_metadata.csv"

        with open(metadata_path, "w", newline="", encoding="utf-8") as csv_file:

            writer = csv.writer(csv_file)

            writer.writerow([
                "image_path",
                "label",
                "participant_id"
            ])

            for index, sample in enumerate(
                tqdm(split_data, desc=f"Saving {split_name} images")
            ):

                label = label_names[int(sample["label"])]

                # Create class folder
                class_folder = DATASET_DIR / split_name / label
                class_folder.mkdir(parents=True, exist_ok=True)

                # Save image
                image = sample["image"].convert("RGB")

                image_name = f"{label}_{index:05d}.jpg"

                image_path = class_folder / image_name

                image.save(image_path, quality=95)

                # Save metadata
                relative_path = image_path.relative_to(DATASET_DIR)

                writer.writerow([
                    str(relative_path),
                    label,
                    sample["participant_id"]
                ])

    print("\n" + "=" * 55)
    print("DATASET DOWNLOAD AND ORGANIZATION COMPLETED!")
    print("=" * 55)

    print(f"\nDataset location: {DATASET_DIR}")

    print("\nTraining and testing images saved successfully.")


if __name__ == "__main__":
    download_asl_dataset()