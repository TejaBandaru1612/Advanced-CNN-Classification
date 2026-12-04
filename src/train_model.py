import os
import json
import tensorflow as tf
import matplotlib.pyplot as plt

from build_model import build_cnn_model

# =====================================
# CONFIGURATION
# =====================================

TRAIN_DIR = "dataset/train"

IMAGE_SIZE = (128, 128)

BATCH_SIZE = 32

EPOCHS = 5

SEED = 42

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

# =====================================
# LOAD TRAINING DATA
# =====================================

train_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

# =====================================
# LOAD VALIDATION DATA
# =====================================

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

# =====================================
# CLASS NAMES
# =====================================

class_names = train_dataset.class_names

print("\nClasses:", class_names)

with open("models/class_names.json", "w") as file:
    json.dump(class_names, file)

# =====================================
# OPTIMIZE DATA PIPELINE
# =====================================

AUTOTUNE = tf.data.AUTOTUNE

train_dataset = train_dataset.prefetch(
    AUTOTUNE
)

validation_dataset = validation_dataset.prefetch(
    AUTOTUNE
)

# =====================================
# BUILD CNN MODEL
# =====================================

model = build_cnn_model()

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)

# =====================================
# CALLBACKS
# =====================================

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(
        "models/best_cnn.keras",
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=0.00001,
        verbose=1
    )

]

# =====================================
# START TRAINING
# =====================================

print("\nSTARTING CNN TRAINING...\n")

history = model.fit(

    train_dataset,

    validation_data=validation_dataset,

    epochs=EPOCHS,

    callbacks=callbacks

)

# =====================================
# SAVE FINAL MODEL
# =====================================

model.save("models/final_cnn.keras")

# =====================================
# SAVE TRAINING HISTORY
# =====================================

with open("results/training_history.json", "w") as file:

    json.dump(history.history, file)

# =====================================
# ACCURACY GRAPH
# =====================================

plt.figure(figsize=(10, 6))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("CNN Training vs Validation Accuracy")

plt.xlabel("Epochs")

plt.ylabel("Accuracy")

plt.legend()

plt.savefig("results/accuracy_graph.png")

plt.show()

# =====================================
# LOSS GRAPH
# =====================================

plt.figure(figsize=(10, 6))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("CNN Training vs Validation Loss")

plt.xlabel("Epochs")

plt.ylabel("Loss")

plt.legend()

plt.savefig("results/loss_graph.png")

plt.show()

print("\nCNN TRAINING COMPLETED SUCCESSFULLY!")
