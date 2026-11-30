
import csv
import json
import shutil
from pathlib import Path
from collections import defaultdict

# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = PROJECT_ROOT / "dataset" / "raw" / "test"

RESULTS_CSV = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "selective_preprocessing_results.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "detection_failure_analysis"
)

FAILED_ORIGINAL_DIR = OUTPUT_DIR / "original_failed"
FAILED_CLAHE_DIR = OUTPUT_DIR / "clahe_failed"
BOTH_FAILED_DIR = OUTPUT_DIR / "both_failed"

FOCUS_LETTERS = ["O", "S", "A", "N", "Q"]

# ==========================================
# CREATE OUTPUT FOLDERS
# ==========================================

for folder in [
    OUTPUT_DIR,
    FAILED_ORIGINAL_DIR,
    FAILED_CLAHE_DIR,
    BOTH_FAILED_DIR
]:
    folder.mkdir(parents=True, exist_ok=True)


# ==========================================
# LOAD EXPERIMENT RESULTS
# ==========================================

def load_results():

    if not RESULTS_CSV.exists():
        raise FileNotFoundError(
            f"Results file not found: {RESULTS_CSV}"
        )

    results = []

    with open(
        RESULTS_CSV,
        "r",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            row["original_detected"] = (
                row["original_detected"].strip().lower()
                == "true"
            )

            row["clahe_detected"] = (
                row["clahe_detected"].strip().lower()
                == "true"
            )

            results.append(row)

    return results


# ==========================================
# ANALYZE FAILURES
# ==========================================

def analyze_failures(results):

    summary = defaultdict(
        lambda: {
            "total": 0,
            "original_detected": 0,
            "original_failed": 0,
            "clahe_detected": 0,
            "clahe_failed": 0,
            "both_detected": 0,
            "both_failed": 0,
            "original_only_failed": 0,
            "clahe_only_failed": 0
        }
    )

    original_failed = []
    clahe_failed = []
    both_failed = []

    for row in results:

        letter = row["letter"]

        original = row["original_detected"]
        clahe = row["clahe_detected"]

        stats = summary[letter]

        stats["total"] += 1

        if original:
            stats["original_detected"] += 1
        else:
            stats["original_failed"] += 1
            original_failed.append(row)

        if clahe:
            stats["clahe_detected"] += 1
        else:
            stats["clahe_failed"] += 1
            clahe_failed.append(row)

        if original and clahe:
            stats["both_detected"] += 1

        elif not original and not clahe:
            stats["both_failed"] += 1
            both_failed.append(row)

        elif not original and clahe:
            stats["original_only_failed"] += 1

        elif original and not clahe:
            stats["clahe_only_failed"] += 1

    return (
        summary,
        original_failed,
        clahe_failed,
        both_failed
    )


# ==========================================
# COPY FAILED IMAGES
# ==========================================

def copy_failed_images(failed_rows, destination):

    copied = 0
    missing = 0

    for row in failed_rows:

        letter = row["letter"]
        image_name = row["image"]

        source = DATASET_PATH / letter / image_name

        if not source.exists():
            missing += 1
            continue

        letter_folder = destination / letter
        letter_folder.mkdir(
            parents=True,
            exist_ok=True
        )

        target = letter_folder / image_name

        shutil.copy2(source, target)

        copied += 1

    return copied, missing


# ==========================================
# SAVE CSV REPORT
# ==========================================

def save_csv_report(summary):

    report_path = OUTPUT_DIR / "letter_failure_summary.csv"

    fieldnames = [
        "letter",
        "total",
        "original_detected",
        "original_failed",
        "original_failure_rate",
        "clahe_detected",
        "clahe_failed",
        "clahe_failure_rate",
        "both_detected",
        "both_failed",
        "original_only_failed",
        "clahe_only_failed"
    ]

    with open(
        report_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for letter, stats in sorted(summary.items()):

            total = stats["total"]

            original_failure_rate = (
                stats["original_failed"] / total * 100
                if total else 0
            )

            clahe_failure_rate = (
                stats["clahe_failed"] / total * 100
                if total else 0
            )

            writer.writerow({
                "letter": letter,
                **stats,
                "original_failure_rate": round(
                    original_failure_rate, 2
                ),
                "clahe_failure_rate": round(
                    clahe_failure_rate, 2
                )
            })

    return report_path


# ==========================================
# SAVE DETAILED FAILURE LISTS
# ==========================================

def save_failure_list(rows, filename):

    path = OUTPUT_DIR / filename

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "letter",
                "image",
                "original_detected",
                "clahe_detected"
            ]
        )

        writer.writeheader()
        writer.writerows(rows)

    return path


# ==========================================
# MAIN
# ==========================================

def main():

    print("\nLoading experiment results...")

    results = load_results()

    print(f"Total records loaded: {len(results)}")

    (
        summary,
        original_failed,
        clahe_failed,
        both_failed
    ) = analyze_failures(results)

    # Copy failed images into separate folders
    print("\nCopying failed images...")

    original_copied, original_missing = copy_failed_images(
        original_failed,
        FAILED_ORIGINAL_DIR
    )

    clahe_copied, clahe_missing = copy_failed_images(
        clahe_failed,
        FAILED_CLAHE_DIR
    )

    both_copied, both_missing = copy_failed_images(
        both_failed,
        BOTH_FAILED_DIR
    )

    # Save reports
    csv_report = save_csv_report(summary)

    save_failure_list(
        original_failed,
        "original_failed_images.csv"
    )

    save_failure_list(
        clahe_failed,
        "clahe_failed_images.csv"
    )

    save_failure_list(
        both_failed,
        "both_failed_images.csv"
    )

    # Focus letter report
    focus_report = {}

    for letter in FOCUS_LETTERS:

        if letter in summary:

            focus_report[letter] = summary[letter]

    json_report = {
        "total_images": len(results),
        "total_original_failed": len(original_failed),
        "total_clahe_failed": len(clahe_failed),
        "total_both_failed": len(both_failed),
        "focus_letters": focus_report
    }

    json_path = OUTPUT_DIR / "detection_failure_report.json"

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            json_report,
            file,
            indent=4
        )

    # ======================================
    # DISPLAY RESULTS
    # ======================================

    print("\n========== FAILURE ANALYSIS ==========")

    print(f"Total images: {len(results)}")

    print(
        f"Original failed: {len(original_failed)}"
    )

    print(
        f"CLAHE failed: {len(clahe_failed)}"
    )

    print(
        f"Both methods failed: {len(both_failed)}"
    )

    print("\n========== FOCUS LETTERS ==========")

    for letter in FOCUS_LETTERS:

        if letter not in summary:
            continue

        stats = summary[letter]

        print(f"\nLetter: {letter}")
        print(f"Total: {stats['total']}")
        print(
            f"Original failed: {stats['original_failed']}"
        )
        print(
            f"CLAHE failed: {stats['clahe_failed']}"
        )
        print(
            f"Both failed: {stats['both_failed']}"
        )
        print(
            f"Original only failed: "
            f"{stats['original_only_failed']}"
        )
        print(
            f"CLAHE only failed: "
            f"{stats['clahe_only_failed']}"
        )

    print("\n========== COPIED IMAGES ==========")

    print(
        f"Original failed images copied: {original_copied}"
    )

    print(
        f"CLAHE failed images copied: {clahe_copied}"
    )

    print(
        f"Both failed images copied: {both_copied}"
    )

    print("\n========== REPORTS SAVED ==========")

    print(f"CSV summary: {csv_report}")
    print(f"JSON report: {json_path}")

    print("\nExperiment analysis completed successfully!")


if __name__ == "__main__":
    main()
