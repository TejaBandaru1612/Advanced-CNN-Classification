import os
import random
import matplotlib.pyplot as plt
from PIL import Image

# Dataset path
DATASET_PATH = "dataset/train"

# Class names
CLASSES = [
    "buildings",
    "forest",
    "glacier",
    "mountain",
    "sea",
    "street",
]

# --------------------------------
# 1. DISPLAY SAMPLE IMAGES
# --------------------------------
plt.figure(figsize=(15, 10))

for index, class_name in enumerate(CLASSES):
    class_path = os.path.join(DATASET_PATH, class_name)

    images = os.listdir(class_path)
    random_image = random.choice(images)
    image_path = os.path.join(class_path, random_image)
    image = Image.open(image_path)

    plt.subplot(2, 3, index + 1)
    plt.imshow(image)
    plt.title(class_name.upper())
    plt.axis("off")

plt.suptitle("Intel Image Classification - Sample Images", fontsize=16)
plt.tight_layout()
plt.savefig("results/sample_images.png")
plt.show()

# --------------------------------
# 2. CLASS DISTRIBUTION
# --------------------------------
class_counts = []

for class_name in CLASSES:
    class_path = os.path.join(DATASET_PATH, class_name)

    count = len([
        f for f in os.listdir(class_path)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])

    class_counts.append(count)

plt.figure(figsize=(10, 6))
plt.bar(CLASSES, class_counts)
plt.title("Training Dataset Class Distribution")
plt.xlabel("Classes")
plt.ylabel("Number of Images")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("results/class_distribution.png")
plt.show()

# --------------------------------
# 3. IMAGE DIMENSION ANALYSIS
# --------------------------------
print("\nIMAGE DIMENSION ANALYSIS")

for class_name in CLASSES:
    class_path = os.path.join(DATASET_PATH, class_name)
    image_files = os.listdir(class_path)
    sample_image = random.choice(image_files)
    image_path = os.path.join(class_path, sample_image)
    image = Image.open(image_path)

    print(
        f"{class_name}: "
        f"Width = {image.width}, "
        f"Height = {image.height}, "
        f"Mode = {image.mode}"
    )

print("\nDataset Visualization Completed!")
