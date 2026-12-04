import tensorflow as tf
import numpy as np
import json
import os
import sys
import matplotlib.pyplot as plt

# =====================================
# CONFIGURATION
# =====================================

MODEL_PATH = "models/best_cnn.keras"
CLASS_PATH = "models/class_names.json"

IMAGE_SIZE = (128, 128)

# =====================================
# LOAD TRAINED MODEL
# =====================================

print("\nLoading CNN Model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model Loaded Successfully!")

# =====================================
# LOAD CLASS NAMES
# =====================================

with open(CLASS_PATH, "r") as file:
    class_names = json.load(file)

print("Classes:", class_names)


# =====================================
# IMAGE PREDICTION FUNCTION
# =====================================

def predict_image(image_path):

    if not os.path.exists(image_path):
        print("\nError: Image not found!")
        return

    # Load image
    image = tf.keras.utils.load_img(
        image_path,
        target_size=IMAGE_SIZE,
        color_mode="rgb"
    )

    # Convert image into array
    image_array = tf.keras.utils.img_to_array(image)

    # Add batch dimension
    image_array = np.expand_dims(image_array, axis=0)

    # Model prediction
    predictions = model.predict(image_array, verbose=0)[0]

    # Get predicted class
    predicted_index = np.argmax(predictions)

    predicted_class = class_names[predicted_index]

    confidence = predictions[predicted_index] * 100

    # =================================
    # DISPLAY RESULTS
    # =================================

    print("\n" + "=" * 45)

    print("          CNN IMAGE PREDICTION")

    print("=" * 45)

    print("\nImage:", os.path.basename(image_path))

    print("\nPredicted Class:", predicted_class)

    print(f"Confidence: {confidence:.2f}%")

    print("\nCLASS PROBABILITIES")

    print("-" * 45)

    for i, class_name in enumerate(class_names):

        probability = predictions[i] * 100

        print(f"{class_name:15s}: {probability:.2f}%")

    print("=" * 45)

    print("\nNote: Predictions are not guaranteed to be correct.")

    # =================================
    # VISUALIZE PREDICTION
    # =================================

    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)

    plt.imshow(image)

    plt.title(f"Predicted: {predicted_class}")

    plt.axis("off")

    plt.subplot(1, 2, 2)

    plt.barh(class_names, predictions * 100)

    plt.xlabel("Probability (%)")

    plt.title("Class Probabilities")

    plt.tight_layout()

    os.makedirs("results", exist_ok=True)

    plt.savefig("results/prediction_result.png")

    plt.show()


# =====================================
# MAIN PROGRAM
# =====================================

if __name__ == "__main__":

    if len(sys.argv) > 1:

        image_path = sys.argv[1]

    else:

        image_path = input(
            "\nEnter image path: "
        )

    predict_image(image_path)
