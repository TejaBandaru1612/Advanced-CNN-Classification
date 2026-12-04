import tensorflow as tf
import matplotlib.pyplot as plt

# =====================================
# CONFIGURATION
# =====================================

TRAIN_DIR = "dataset/train"
TEST_DIR = "dataset/test"

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
SEED = 42

# =====================================
# LOAD TRAINING DATASET
# =====================================

train_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int"
)

# =====================================
# LOAD VALIDATION DATASET
# =====================================

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int"
)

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
# CLASS INFORMATION
# =====================================

class_names = train_dataset.class_names

print("\nCLASS NAMES:")
print(class_names)

# =====================================
# DATA AUGMENTATION
# =====================================

data_augmentation = tf.keras.Sequential([

    tf.keras.layers.RandomFlip("horizontal"),

    tf.keras.layers.RandomRotation(0.1),

    tf.keras.layers.RandomZoom(0.1),

], name="data_augmentation")

# =====================================
# DATASET OPTIMIZATION
# =====================================

AUTOTUNE = tf.data.AUTOTUNE

train_dataset = train_dataset.prefetch(
    buffer_size=AUTOTUNE
)

validation_dataset = validation_dataset.prefetch(
    buffer_size=AUTOTUNE
)

test_dataset = test_dataset.prefetch(
    buffer_size=AUTOTUNE
)

# =====================================
# DISPLAY DATASET INFORMATION
# =====================================

print("\nDATASET INFORMATION")

print("Training batches:",
      tf.data.experimental.cardinality(train_dataset).numpy())

print("Validation batches:",
      tf.data.experimental.cardinality(validation_dataset).numpy())

print("Testing batches:",
      tf.data.experimental.cardinality(test_dataset).numpy())

# =====================================
# CHECK IMAGE SHAPE
# =====================================

for images, labels in train_dataset.take(1):

    print("\nIMAGE SHAPE:", images.shape)

    print("LABEL SHAPE:", labels.shape)

    print("PIXEL MINIMUM:",
          tf.reduce_min(images).numpy())

    print("PIXEL MAXIMUM:",
          tf.reduce_max(images).numpy())

# =====================================
# VISUALIZE AUGMENTED IMAGES
# =====================================

plt.figure(figsize=(10, 8))

for images, labels in train_dataset.take(1):

    augmented_images = data_augmentation(
        images,
        training=True
    )

    for i in range(9):

        plt.subplot(3, 3, i + 1)

        plt.imshow(
            augmented_images[i].numpy().astype("uint8")
        )

        plt.title(class_names[labels[i].numpy()])

        plt.axis("off")

plt.suptitle("Data Augmentation Examples")

plt.tight_layout()

plt.savefig("results/augmented_images.png")

plt.show()

print("\nIMAGE PREPROCESSING COMPLETED!")
