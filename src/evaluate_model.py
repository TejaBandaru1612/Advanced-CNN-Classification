import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

# =====================================
# CONFIGURATION
# =====================================

TEST_DIR = "dataset/test"

MODEL_PATH = "models/best_cnn.keras"

IMAGE_SIZE = (128, 128)

BATCH_SIZE = 32

# =====================================
# LOAD TRAINED MODEL
# =====================================

model = tf.keras.models.load_model(MODEL_PATH)

print("\nCNN MODEL LOADED SUCCESSFULLY!")

# =====================================
# LOAD CLASS NAMES
# =====================================

with open("models/class_names.json", "r") as file:
    class_names = json.load(file)

print("\nClasses:", class_names)

# =====================================
# LOAD TEST DATASET
# =====================================

test_dataset = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,
    label_mode="int"
)

# =====================================
# MODEL EVALUATION
# =====================================

test_loss, test_accuracy = model.evaluate(test_dataset)

print("\nTEST RESULTS")

print("Test Loss:", test_loss)

print("Test Accuracy:", test_accuracy * 100, "%")

# =====================================
# PREDICTIONS
# =====================================

y_true = np.concatenate([
    labels.numpy()
    for images, labels in test_dataset
])

y_prob = model.predict(test_dataset)

y_pred = np.argmax(y_prob, axis=1)

# =====================================
# CLASSIFICATION REPORT
# =====================================

print("\nCLASSIFICATION REPORT\n")

report = classification_report(
    y_true,
    y_pred,
    target_names=class_names
)

print(report)

# =====================================
# CONFUSION MATRIX
# =====================================

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("CNN Confusion Matrix")

plt.xlabel("Predicted Class")

plt.ylabel("Actual Class")

plt.tight_layout()

plt.savefig("results/confusion_matrix.png")

plt.show()

print("\nMODEL EVALUATION COMPLETED!")
