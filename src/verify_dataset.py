from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset" / "raw"

for split in ["train", "test"]:

    split_path = DATASET_DIR / split

    print("\n" + "=" * 40)
    print(f"{split.upper()} DATASET VERIFICATION")
    print("=" * 40)

    total_images = 0
    total_classes = 0

    for class_folder in sorted(split_path.iterdir()):

        if class_folder.is_dir():

            images = list(class_folder.glob("*.jpg"))
            count = len(images)

            print(f"{class_folder.name:10} : {count} images")

            total_images += count
            total_classes += 1

    print("-" * 40)
    print("Total Classes:", total_classes)
    print("Total Images:", total_images)

print("\nDataset verification completed!")