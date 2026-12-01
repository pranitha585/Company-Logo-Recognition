
import os
import cv2

dataset_path = "dataset"

companies = [
    "Nike",
    "Adidas",
    "Apple",
    "Google",
    "Amazon",
    "Microsoft",
    "Samsung",
    "Puma",
    "Coca-Cola",
    "BMW"
]

total_images = 0
total_corrupted = 0

print("\n===== DATASET VERIFICATION =====\n")

for company in companies:

    folder_path = os.path.join(dataset_path, company)

    if not os.path.exists(folder_path):
        print(company, "- Folder missing!")
        continue

    images = os.listdir(folder_path)

    valid_images = 0
    corrupted_images = 0

    print("\nCompany:", company)

    for image in images:

        image_path = os.path.join(folder_path, image)

        if image.lower().endswith(
            (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff")
        ):

            img = cv2.imread(image_path)

            if img is not None:
                valid_images += 1

            else:
                corrupted_images += 1

                print("CORRUPTED IMAGE:", image_path)

    total_images += valid_images
    total_corrupted += corrupted_images

    print("Valid images:", valid_images)
    print("Corrupted images:", corrupted_images)
    print("-----------------------------")

print("\n===== FINAL RESULT =====")

print("Total valid images:", total_images)
print("Total corrupted images:", total_corrupted)

print("\nDataset verification completed!")
