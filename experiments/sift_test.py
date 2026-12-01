
import os
import cv2

dataset_path = "dataset"

sift = cv2.SIFT_create(nfeatures=1000)

image_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

total_images = 0
images_with_features = 0
images_without_features = 0

print("===== SIFT FEATURE EXTRACTION =====")

for company in os.listdir(dataset_path):

    company_path = os.path.join(dataset_path, company)

    if os.path.isdir(company_path):

        for filename in os.listdir(company_path):

            if filename.lower().endswith(image_extensions):

                image_path = os.path.join(company_path, filename)

                image = cv2.imread(image_path)

                if image is not None:

                    total_images += 1

                    gray = cv2.cvtColor(
                        image, cv2.COLOR_BGR2GRAY
                    )

                    keypoints, descriptors = sift.detectAndCompute(
                        gray, None
                    )

                    if descriptors is not None and len(keypoints) > 0:

                        images_with_features += 1

                        print(
                            company, filename,
                            ":", len(keypoints), "keypoints"
                        )

                    else:

                        images_without_features += 1

                        print(
                            company, filename,
                            ": No features detected"
                        )

print("\n===== SIFT SUMMARY =====")

print("Total images:", total_images)
print("Images with features:", images_with_features)
print("Images without features:", images_without_features)
