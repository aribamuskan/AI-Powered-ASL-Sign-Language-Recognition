
import json
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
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
RESULTS_DIR = PROJECT_ROOT / "dataset" / "processed" / "training_results"

TRAIN_FILE = DATA_DIR / "train_features_conf_0.1.csv"

MODEL_PATH = MODEL_DIR / "asl_classifier.keras"
SCALER_PATH = MODEL_DIR / "scaler.npz"
ENCODER_PATH = MODEL_DIR / "label_encoder.json"

RANDOM_STATE = 42
TEST_SIZE = 0.20

EPOCHS = 100
BATCH_SIZE = 32

tf.keras.utils.set_random_seed(RANDOM_STATE)


# ==========================================
# 2. CREATE DIRECTORIES
# ==========================================

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 3. LOAD TRAINING DATA
# ==========================================

def load_training_data():

    print("\nLoading training dataset...")

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Training file not found: {TRAIN_FILE}"
        )

    df = pd.read_csv(TRAIN_FILE)

    print("Dataset shape:", df.shape)

    if df.isnull().sum().sum() > 0:
        raise ValueError("Dataset contains missing values.")

    X = df.drop(columns=["label"]).values.astype(np.float32)

    y = df["label"].values

    if X.shape[1] != 63:
        raise ValueError(
            f"Expected 63 features, received {X.shape[1]}"
        )

    print("Total samples:", len(X))
    print("Total features:", X.shape[1])
    print("Total classes:", len(np.unique(y)))

    return X, y


# ==========================================
# 4. ENCODE LABELS
# ==========================================

def encode_labels(y):

    encoder = LabelEncoder()

    y_encoded = encoder.fit_transform(y)

    print("\nAlphabet classes:")

    print(encoder.classes_)

    # Save label encoder classes
    with open(
        ENCODER_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            encoder.classes_.tolist(),
            file,
            indent=4
        )

    return y_encoded, encoder


# ==========================================
# 5. SPLIT TRAINING AND VALIDATION DATA
# ==========================================

def split_data(X, y):

    X_train, X_val, y_train, y_val = train_test_split(

        X,
        y,

        test_size=TEST_SIZE,

        random_state=RANDOM_STATE,

        stratify=y
    )

    print("\nDataset split:")

    print("Training samples:", len(X_train))

    print("Validation samples:", len(X_val))

    return X_train, X_val, y_train, y_val


# ==========================================
# 6. FEATURE SCALING
# ==========================================

def scale_features(X_train, X_val):

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)

    X_val_scaled = scaler.transform(X_val)

    X_train_scaled = X_train_scaled.astype(np.float32)

    X_val_scaled = X_val_scaled.astype(np.float32)

    # Save scaler parameters
    np.savez(
        SCALER_PATH,
        mean=scaler.mean_,
        scale=scaler.scale_
    )

    print("\nFeature scaling completed.")

    return X_train_scaled, X_val_scaled


# ==========================================
# 7. HANDLE CLASS IMBALANCE
# ==========================================

def calculate_class_weights(y_train):

    classes = np.unique(y_train)

    weights = compute_class_weight(

        class_weight="balanced",

        classes=classes,

        y=y_train
    )

    class_weights = {

        int(class_id): float(weight)

        for class_id, weight in zip(classes, weights)
    }

    print("\nClass weights calculated.")

    return class_weights


# ==========================================
# 8. BUILD ANN MODEL
# ==========================================

def build_model(input_features, number_of_classes):

    model = tf.keras.Sequential([

        tf.keras.layers.Input(
            shape=(input_features,)
        ),

        tf.keras.layers.Dense(
            128,
            activation="relu"
        ),

        tf.keras.layers.BatchNormalization(),

        tf.keras.layers.Dropout(0.3),

        tf.keras.layers.Dense(
            64,
            activation="relu"
        ),

        tf.keras.layers.BatchNormalization(),

        tf.keras.layers.Dropout(0.2),

        tf.keras.layers.Dense(
            32,
            activation="relu"
        ),

        tf.keras.layers.Dense(
            number_of_classes,
            activation="softmax"
        )

    ])

    model.compile(

        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),

        loss="sparse_categorical_crossentropy",

        metrics=["accuracy"]
    )

    print("\nModel architecture:")

    model.summary()

    return model


# ==========================================
# 9. TRAIN MODEL
# ==========================================

def train_model(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    class_weights
):

    callbacks = [

        tf.keras.callbacks.EarlyStopping(

            monitor="val_loss",

            patience=12,

            restore_best_weights=True
        ),

        tf.keras.callbacks.ModelCheckpoint(

            filepath=str(MODEL_PATH),

            monitor="val_loss",

            save_best_only=True,

            verbose=1
        ),

        tf.keras.callbacks.ReduceLROnPlateau(

            monitor="val_loss",

            factor=0.5,

            patience=5,

            min_lr=0.00001,

            verbose=1
        )

    ]

    print("\nStarting model training...")

    history = model.fit(

        X_train,

        y_train,

        validation_data=(X_val, y_val),

        epochs=EPOCHS,

        batch_size=BATCH_SIZE,

        class_weight=class_weights,

        callbacks=callbacks,

        verbose=1
    )

    return history


# ==========================================
# 10. EVALUATE MODEL
# ==========================================

def evaluate_model(model, X_val, y_val, encoder):

    print("\nEvaluating validation dataset...")

    loss, accuracy = model.evaluate(
        X_val,
        y_val,
        verbose=0
    )

    print("\nValidation Loss:", round(loss, 4))

    print(
        "Validation Accuracy:",
        round(accuracy * 100, 2),
        "%"
    )

    predictions = model.predict(
        X_val,
        verbose=0
    )

    predicted_classes = np.argmax(
        predictions,
        axis=1
    )

    print("\nClassification Report:\n")

    report = classification_report(

        y_val,

        predicted_classes,

        labels=np.arange(len(encoder.classes_)),

        target_names=encoder.classes_,

        zero_division=0
    )

    print(report)

    report_path = RESULTS_DIR / "classification_report.txt"

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(report)

    # Confusion matrix
    cm = confusion_matrix(
        y_val,
        predicted_classes,
        labels=np.arange(len(encoder.classes_))
    )

    display = ConfusionMatrixDisplay(

        confusion_matrix=cm,

        display_labels=encoder.classes_
    )

    fig, ax = plt.subplots(figsize=(15, 13))

    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45,
        colorbar=False
    )

    plt.title("ASL Alphabet Recognition - Confusion Matrix")

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "confusion_matrix.png",
        dpi=200
    )

    plt.close()

    return accuracy, loss


# ==========================================
# 11. PLOT TRAINING HISTORY
# ==========================================

def plot_training_history(history):

    # Accuracy plot
    plt.figure(figsize=(9, 5))

    plt.plot(
        history.history["accuracy"],
        label="Training Accuracy"
    )

    plt.plot(
        history.history["val_accuracy"],
        label="Validation Accuracy"
    )

    plt.title("Model Accuracy")

    plt.xlabel("Epoch")

    plt.ylabel("Accuracy")

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "accuracy_plot.png",
        dpi=200
    )

    plt.close()

    # Loss plot
    plt.figure(figsize=(9, 5))

    plt.plot(
        history.history["loss"],
        label="Training Loss"
    )

    plt.plot(
        history.history["val_loss"],
        label="Validation Loss"
    )

    plt.title("Model Loss")

    plt.xlabel("Epoch")

    plt.ylabel("Loss")

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "loss_plot.png",
        dpi=200
    )

    plt.close()

    print("\nTraining graphs saved.")


# ==========================================
# 12. MAIN FUNCTION
# ==========================================

def main():

    print("\n" + "=" * 55)

    print("       ASL DEEP LEARNING MODEL TRAINING")

    print("=" * 55)

    # Load dataset
    X, y = load_training_data()

    # Encode labels
    y_encoded, encoder = encode_labels(y)

    # Split data
    X_train, X_val, y_train, y_val = split_data(
        X,
        y_encoded
    )

    # Scale features
    X_train, X_val = scale_features(
        X_train,
        X_val
    )

    # Calculate class weights
    class_weights = calculate_class_weights(
        y_train
    )

    # Build ANN
    model = build_model(
        input_features=X_train.shape[1],
        number_of_classes=len(encoder.classes_)
    )

    # Train
    history = train_model(
        model,
        X_train,
        y_train,
        X_val,
        y_val,
        class_weights
    )

    # Load best saved model
    best_model = tf.keras.models.load_model(
        MODEL_PATH
    )

    # Evaluate
    accuracy, loss = evaluate_model(
        best_model,
        X_val,
        y_val,
        encoder
    )

    # Plot graphs
    plot_training_history(history)

    print("\n" + "=" * 55)

    print("       MODEL TRAINING COMPLETED!")

    print("=" * 55)

    print(
        f"Validation Accuracy: {accuracy * 100:.2f}%"
    )

    print("Model saved:", MODEL_PATH)

    print("Scaler saved:", SCALER_PATH)

    print("Encoder saved:", ENCODER_PATH)

    print("Results saved:", RESULTS_DIR)


if __name__ == "__main__":

    main()
