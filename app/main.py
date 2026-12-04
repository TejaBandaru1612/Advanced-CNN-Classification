import tensorflow as tf
import numpy as np
import json
import time

from fastapi import FastAPI, UploadFile, File, HTTPException
from PIL import Image, ImageOps, UnidentifiedImageError
from io import BytesIO

# =====================================
# CONFIGURATION
# =====================================

MODEL_PATH = "models/best_cnn.keras"

CLASS_PATH = "models/class_names.json"

IMAGE_SIZE = (128, 128)

MAX_FILE_SIZE = 10 * 1024 * 1024

MAX_IMAGE_PIXELS = 20_000_000

# =====================================
# FASTAPI INITIALIZATION
# =====================================

app = FastAPI(
    title="Advanced CNN Classification API",
    description="Natural Scene Image Classification",
    version="1.1.0"
)

# =====================================
# LOAD MODEL
# =====================================

model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_PATH, "r") as file:
    class_names = json.load(file)

print("CNN Model Loaded Successfully!")

# =====================================
# HOME ENDPOINT
# =====================================

@app.get("/")
def home():

    return {
        "message": "CNN Classification API is running",
        "model": "Advanced CNN Classifier",
        "version": "1.1.0",
        "classes": class_names
    }

# =====================================
# HEALTH CHECK
# =====================================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": model is not None
    }

# =====================================
# PREDICTION ENDPOINT
# =====================================

@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):

    allowed_types = [
        "image/jpeg",
        "image/png",
        "image/webp"
    ]

    if file.content_type not in allowed_types:

        raise HTTPException(
            status_code=400,
            detail="Only JPEG, PNG and WEBP images are supported."
        )

    try:

        contents = await file.read(MAX_FILE_SIZE + 1)

        if len(contents) > MAX_FILE_SIZE:

            raise HTTPException(
                status_code=413,
                detail="Image exceeds the 10 MB upload limit."
            )

        # Image validation and preprocessing

        try:

            image = Image.open(BytesIO(contents))

            if image.format not in ["JPEG", "PNG", "WEBP"]:

                raise HTTPException(
                    status_code=400,
                    detail="Unsupported image format."
                )

            if image.width * image.height > MAX_IMAGE_PIXELS:

                raise HTTPException(
                    status_code=400,
                    detail="Image dimensions are too large."
                )

            image = ImageOps.exif_transpose(image)

            image.load()

            image = image.convert("RGB")

            image = image.resize(IMAGE_SIZE)

        except HTTPException:
            raise

        except (
            UnidentifiedImageError,
            OSError,
            Image.DecompressionBombError
        ):

            raise HTTPException(
                status_code=400,
                detail="Invalid or corrupted image."
            )

        image_array = np.asarray(
            image,
            dtype=np.float32
        )

        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        # Measure CNN inference time

        start_time = time.perf_counter()

        predictions = model.predict(
            image_array,
            verbose=0
        )[0]

        inference_time = (
            time.perf_counter() - start_time
        ) * 1000

        predicted_index = int(np.argmax(predictions))

        predicted_class = class_names[predicted_index]

        confidence = float(predictions[predicted_index])

        probabilities = {
            class_names[i]: round(
                float(predictions[i]) * 100,
                2
            )
            for i in range(len(class_names))
        }

        return {

            "filename": file.filename,

            "predicted_class": predicted_class,

            "confidence": round(
                confidence * 100,
                2
            ),

            "probabilities": probabilities,

            "inference_time_ms": round(
                inference_time,
                2
            ),

            "model_version": "CNN_V1"

        }

    except HTTPException:
        raise

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="An internal prediction error occurred."
        )
