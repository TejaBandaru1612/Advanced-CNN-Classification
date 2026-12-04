import tensorflow as tf
from tensorflow.keras import layers, models

# ==========================================
# CONFIGURATION
# ==========================================

IMAGE_SIZE = 128
CHANNELS = 3
NUM_CLASSES = 6

# ==========================================
# DATA AUGMENTATION
# ==========================================

data_augmentation = models.Sequential([

    layers.RandomFlip("horizontal"),

    layers.RandomRotation(0.1),

    layers.RandomZoom(0.1),

], name="data_augmentation")


# ==========================================
# CNN MODEL ARCHITECTURE
# ==========================================

def build_cnn_model():

    inputs = layers.Input(
        shape=(IMAGE_SIZE, IMAGE_SIZE, CHANNELS)
    )

    # Normalization
    x = layers.Rescaling(1./255)(inputs)

    # Data Augmentation
    x = data_augmentation(x)

    # --------------------------------------
    # CONVOLUTION BLOCK 1
    # --------------------------------------

    x = layers.Conv2D(
        32,
        (3, 3),
        padding="same",
        use_bias=False
    )(x)

    x = layers.BatchNormalization()(x)

    x = layers.Activation("relu")(x)

    x = layers.MaxPooling2D(
        (2, 2)
    )(x)

    # --------------------------------------
    # CONVOLUTION BLOCK 2
    # --------------------------------------

    x = layers.Conv2D(
        64,
        (3, 3),
        padding="same",
        use_bias=False
    )(x)

    x = layers.BatchNormalization()(x)

    x = layers.Activation("relu")(x)

    x = layers.MaxPooling2D(
        (2, 2)
    )(x)

    # --------------------------------------
    # CONVOLUTION BLOCK 3
    # --------------------------------------

    x = layers.Conv2D(
        128,
        (3, 3),
        padding="same",
        use_bias=False
    )(x)

    x = layers.BatchNormalization()(x)

    x = layers.Activation("relu")(x)

    x = layers.MaxPooling2D(
        (2, 2)
    )(x)

    # --------------------------------------
    # CONVOLUTION BLOCK 4
    # --------------------------------------

    x = layers.Conv2D(
        256,
        (3, 3),
        padding="same",
        use_bias=False
    )(x)

    x = layers.BatchNormalization()(x)

    x = layers.Activation("relu")(x)

    # --------------------------------------
    # CLASSIFICATION HEAD
    # --------------------------------------

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(
        128,
        activation="relu"
    )(x)

    x = layers.Dropout(0.5)(x)

    outputs = layers.Dense(
        NUM_CLASSES,
        activation="softmax"
    )(x)

    # --------------------------------------
    # BUILD MODEL
    # --------------------------------------

    model = models.Model(
        inputs=inputs,
        outputs=outputs,
        name="Advanced_CNN_Classifier"
    )

    return model


# ==========================================
# INITIALIZE MODEL
# ==========================================

model = build_cnn_model()

# ==========================================
# COMPILE MODEL
# ==========================================

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)

# ==========================================
# MODEL SUMMARY
# ==========================================

print("\nCNN MODEL ARCHITECTURE\n")

model.summary()

print("\nCNN MODEL CREATED SUCCESSFULLY!")
