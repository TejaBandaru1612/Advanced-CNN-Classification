import os

DATASET_PATH = "dataset"

folders = ["train", "test", "prediction"]

for folder in folders:
    path = os.path.join(DATASET_PATH, folder)

    print(f"\n{'='*40}")
    print(f"Checking: {folder}")
    print(f"{'='*40}")

    if not os.path.exists(path):
        print("Folder not found!")
        continue

    if folder == "prediction":
        images = [
            f for f in os.listdir(path)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        print(f"Total prediction images: {len(images)}")

    else:
        for class_name in sorted(os.listdir(path)):
            class_path = os.path.join(path, class_name)

            if os.path.isdir(class_path):
                images = [
                    f for f in os.listdir(class_path)
                    if f.lower().endswith((".jpg", ".jpeg", ".png"))
                ]

                print(f"{class_name}: {len(images)} images")
