
import json
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "dataset" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"

RESULTS_DIR = DATA_DIR / "final_evaluation"

TEST_FILE = DATA_DIR / "test_features_conf_0.1.csv"

MODEL_PATH = MODEL_DIR / "asl_classifier.keras"

SCALER_PATH = MODEL_DIR / "scaler.npz"

ENCODER_PATH = MODEL_DIR / "label_encoder.json"

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

def load_model():

    print("\nLoading trained model...")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    model = tf.keras.models.load_model(
        MODEL_PATH
    )

    print("Model loaded successfully.")

    return model


# ==========================================
# 3. LOAD SCALER
# ==========================================

def load_scaler():

    print("\nLoading feature scaler...")

    if not SCALER_PATH.exists():
        raise FileNotFoundError(
            f"Scaler not found: {SCALER_PATH}"
        )

    scaler_data = np.load(SCALER_PATH)

    mean = scaler_data["mean"]

    scale = scaler_data["scale"]

    if len(mean) != 63 or len(scale) != 63:
        raise ValueError(
            "Scaler must contain 63 feature parameters."
        )

    print("Scaler loaded successfully.")

    return mean, scale


# ==========================================
# 4. LOAD LABEL ENCODER
# ==========================================

def load_label_encoder():

    print("\nLoading label encoder...")

    if not ENCODER_PATH.exists():
        raise FileNotFoundError(
            f"Label encoder not found: {ENCODER_PATH}"
        )

    with open(
        ENCODER_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        classes = json.load(file)

    print("Classes:", classes)

    return np.array(classes)


# ==========================================
# 5. LOAD TEST DATASET
# ==========================================

def load_test_data():

    print("\nLoading testing dataset...")

    if not TEST_FILE.exists():
        raise FileNotFoundError(
            f"Test dataset not found: {TEST_FILE}"
        )

    df = pd.read_csv(TEST_FILE)

    if df.isnull().sum().sum() > 0:
        raise ValueError(
            "Testing dataset contains missing values."
        )

    X = df.drop(
        columns=["label"]
    ).values.astype(np.float32)

    y = df["label"].values

    if X.shape[1] != 63:
        raise ValueError(
            f"Expected 63 features, received {X.shape[1]}"
        )

    print("Testing samples:", len(X))

    print("Features:", X.shape[1])

    print("Classes:", len(np.unique(y)))

    return X, y


# ==========================================
# 6. PREPROCESS TEST FEATURES
# ==========================================

def preprocess_test_data(X, mean, scale):

    print("\nScaling testing features...")

    X_scaled = (X - mean) / scale

    X_scaled = X_scaled.astype(
        np.float32
    )

    print("Testing features scaled.")

    return X_scaled


# ==========================================
# 7. GENERATE PREDICTIONS
# ==========================================

def generate_predictions(model, X_test, classes):

    print("\nGenerating predictions...")

    probabilities = model.predict(
        X_test,
        verbose=1
    )

    predicted_indices = np.argmax(
        probabilities,
        axis=1
    )

    predictions = classes[
        predicted_indices
    ]

    confidence_scores = np.max(
        probabilities,
        axis=1
    )

    return predictions, confidence_scores


# ==========================================
# 8. CALCULATE EVALUATION METRICS
# ==========================================

def calculate_metrics(y_true, y_pred, classes):

    print("\nCalculating evaluation metrics...")

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        labels=classes,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        labels=classes,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        labels=classes,
        average="macro",
        zero_division=0
    )

    print("\n" + "=" * 50)

    print("FINAL TEST EVALUATION")

    print("=" * 50)

    print(f"Accuracy:  {accuracy * 100:.2f}%")

    print(f"Precision: {precision * 100:.2f}%")

    print(f"Recall:    {recall * 100:.2f}%")

    print(f"F1-score:  {f1 * 100:.2f}%")

    return accuracy, precision, recall, f1


# ==========================================
# 9. CLASSIFICATION REPORT
# ==========================================

def save_classification_report(
    y_true,
    y_pred,
    classes
):

    print("\nGenerating classification report...")

    report = classification_report(

        y_true,

        y_pred,

        labels=classes,

        target_names=classes,

        zero_division=0

    )

    print("\n", report)

    report_path = (
        RESULTS_DIR / "classification_report.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(report)

    print("Classification report saved.")


# ==========================================
# 10. CONFUSION MATRIX
# ==========================================

def save_confusion_matrix(
    y_true,
    y_pred,
    classes
):

    print("\nGenerating confusion matrix...")

    cm = confusion_matrix(

        y_true,

        y_pred,

        labels=classes

    )

    display = ConfusionMatrixDisplay(

        confusion_matrix=cm,

        display_labels=classes

    )

    fig, ax = plt.subplots(
        figsize=(15, 13)
    )

    display.plot(

        ax=ax,

        cmap="Blues",

        xticks_rotation=45,

        colorbar=False

    )

    plt.title(
        "ASL Alphabet - Final Test Confusion Matrix"
    )

    plt.tight_layout()

    plt.savefig(

        RESULTS_DIR / "confusion_matrix.png",

        dpi=200

    )

    plt.close()

    print("Confusion matrix saved.")


# ==========================================
# 11. SAVE PREDICTION RESULTS
# ==========================================

def save_predictions(
    y_true,
    y_pred,
    confidence
):

    results = pd.DataFrame({

        "actual_label": y_true,

        "predicted_label": y_pred,

        "confidence": confidence,

        "correct": y_true == y_pred

    })

    output_path = (
        RESULTS_DIR / "test_predictions.csv"
    )

    results.to_csv(
        output_path,
        index=False
    )

    print("\nPredictions saved:", output_path)


# ==========================================
# 12. SAVE SUMMARY
# ==========================================

def save_summary(
    accuracy,
    precision,
    recall,
    f1,
    total_samples
):

    summary = {

        "dataset": "test",

        "total_samples": int(total_samples),

        "accuracy": round(float(accuracy), 4),

        "precision_macro": round(float(precision), 4),

        "recall_macro": round(float(recall), 4),

        "f1_score_macro": round(float(f1), 4)

    }

    summary_path = (
        RESULTS_DIR / "evaluation_summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("Evaluation summary saved.")


# ==========================================
# 13. MAIN FUNCTION
# ==========================================

def main():

    print("\n" + "=" * 55)

    print("       ASL FINAL MODEL EVALUATION")

    print("=" * 55)

    # Load components
    model = load_model()

    mean, scale = load_scaler()

    classes = load_label_encoder()

    X_test, y_test = load_test_data()

    # Validate labels
    unknown_labels = set(y_test) - set(classes)

    if unknown_labels:

        raise ValueError(
            f"Unknown testing labels: {unknown_labels}"
        )

    # Scale testing data
    X_test = preprocess_test_data(
        X_test,
        mean,
        scale
    )

    # Generate predictions
    y_pred, confidence = generate_predictions(
        model,
        X_test,
        classes
    )

    # Calculate metrics
    accuracy, precision, recall, f1 = calculate_metrics(
        y_test,
        y_pred,
        classes
    )

    # Save reports
    save_classification_report(
        y_test,
        y_pred,
        classes
    )

    save_confusion_matrix(
        y_test,
        y_pred,
        classes
    )

    save_predictions(
        y_test,
        y_pred,
        confidence
    )

    save_summary(
        accuracy,
        precision,
        recall,
        f1,
        len(y_test)
    )

    print("\n" + "=" * 55)

    print("       FINAL EVALUATION COMPLETED!")

    print("=" * 55)

    print(
        f"Test Accuracy: {accuracy * 100:.2f}%"
    )

    print(
        "Results folder:",
        RESULTS_DIR
    )


if __name__ == "__main__":

    main()
