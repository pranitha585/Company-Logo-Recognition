
import os
import cv2
import numpy as np
import joblib

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# STEP 1: LOAD MOBILENETV2
# ==========================================

print("\n===== LOADING MOBILENETV2 =====")

model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    pooling="avg",
    input_shape=(224, 224, 3)
)

print("MobileNetV2 loaded successfully!")


# ==========================================
# STEP 2: FEATURE EXTRACTION FUNCTION
# ==========================================

def embed(img_bgr):

    height, width = img_bgr.shape[:2]

    scale = min(224 / width, 224 / height)

    new_width = int(width * scale)
    new_height = int(height * scale)

    resized = cv2.resize(
        img_bgr,
        (new_width, new_height)
    )

    canvas = np.full(
        (224, 224, 3),
        127,
        dtype=np.uint8
    )

    x_offset = (224 - new_width) // 2
    y_offset = (224 - new_height) // 2

    canvas[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = resized

    img = cv2.cvtColor(
        canvas,
        cv2.COLOR_BGR2RGB
    )

    x = preprocess_input(
        np.expand_dims(img.astype("float32"), axis=0)
    )

    features = model.predict(x, verbose=0)[0]

    return features


# ==========================================
# STEP 3: LOAD DATASET AND EXTRACT FEATURES
# ==========================================

print("\n===== DATASET LOADING =====")

X = []
y = []
image_paths = []

dataset_path = "dataset"

image_extensions = (
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
)

folder_names = sorted([
    folder for folder in os.listdir(dataset_path)
    if os.path.isdir(os.path.join(dataset_path, folder))
])

# Convert unknown_images folder name to Unknown
class_names = sorted([
    "Unknown" if folder.lower() == "unknown_images" else folder
    for folder in folder_names
])

for folder in folder_names:

    company_path = os.path.join(dataset_path, folder)

    if folder.lower() == "unknown_images":
        label = "Unknown"
    else:
        label = folder

    print("\nLoading:", label)

    for filename in sorted(os.listdir(company_path)):

        if not filename.lower().endswith(image_extensions):
            continue

        image_path = os.path.join(company_path, filename)

        image = cv2.imread(image_path)

        if image is None:
            print("Could not read:", image_path)
            continue

        features = embed(image)

        X.append(features)
        y.append(label)
        image_paths.append(image_path)

X = np.array(X)
y = np.array(y)
image_paths = np.array(image_paths)

print("\nTotal images:", len(X))
print("Total labels:", len(y))
print("Total classes:", len(class_names))
print("Classes:", class_names)
print("Feature shape:", X.shape)


# ==========================================
# STEP 4: SPLIT DATASET
# ==========================================

print("\n===== DATASET SPLITTING =====")

special_images = [
    ("Adidas", "Adidas_Performance.png"),
    ("Adidas", "Adidas_Stripes_Only.jpeg"),
    ("Adidas", "16.jpeg"),
    ("Adidas", "17.jpeg"),
    ("Apple", "17.jpeg"),
    ("Apple", "18.jpeg")
]

special_indices = []

for company, filename in special_images:

    found = False

    for i, path in enumerate(image_paths):

        folder = os.path.basename(os.path.dirname(path))
        current_filename = os.path.basename(path)

        if (
            folder.lower() == company.lower()
            and current_filename.lower() == filename.lower()
        ):

            special_indices.append(i)
            found = True
            break

    if not found:
        raise FileNotFoundError(
            filename + " not found in dataset/" + company + "/"
        )

special_indices = np.array(special_indices)

print("Special training images:", len(special_indices))

all_indices = np.arange(len(X))

remaining_indices = np.array([
    i for i in all_indices
    if i not in special_indices
])

train_indices, test_indices = train_test_split(
    remaining_indices,
    test_size=0.20,
    random_state=42,
    stratify=y[remaining_indices]
)

train_indices = np.concatenate(
    [train_indices, special_indices]
)

X_train = X[train_indices]
X_test = X[test_indices]

y_train = y[train_indices]
y_test = y[test_indices]


# ==========================================
# STEP 4A: DATASET SPLIT VERIFICATION
# ==========================================

print("\n===== DATASET SPLIT CHECK =====")

print("Total images:", len(X))
print("Special training images:", len(special_indices))
print("Training images:", len(X_train))
print("Testing images:", len(X_test))

print("\nTraining images per class:")

for company in class_names:
    count = np.sum(y_train == company)
    print(company, ":", count)

print("\nTesting images per class:")

for company in class_names:
    count = np.sum(y_test == company)
    print(company, ":", count)

print("\nSpecial training images:")

for index in special_indices:
    print(image_paths[index])

assert len(set(train_indices).intersection(set(test_indices))) == 0

assert all(index in train_indices for index in special_indices)

print("\nDataset split verification completed!")


# ==========================================
# STEP 5: FEATURE SCALING
# ==========================================

print("\n===== FEATURE SCALING =====")

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

print("Feature scaling completed!")


# ==========================================
# STEP 6: SVM TRAINING
# ==========================================

print("\n===== SVM TRAINING =====")

svm_model = SVC(
    kernel="linear",
    C=100.0,
    probability=True
)

svm_model.fit(X_train_scaled, y_train)

print("SVM training completed!")


# ==========================================
# STEP 7: MODEL EVALUATION
# ==========================================

print("\n===== MODEL EVALUATION =====")

predictions = svm_model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, predictions)

print("Testing Accuracy:", round(accuracy * 100, 2), "%")


# ==========================================
# STEP 8: CLASSIFICATION REPORT
# ==========================================

print("\n===== CLASSIFICATION REPORT =====")

print(classification_report(
    y_test,
    predictions,
    labels=class_names,
    zero_division=0
))


# ==========================================
# STEP 9: CONFUSION MATRIX
# ==========================================

print("\n===== CONFUSION MATRIX =====")

print(confusion_matrix(
    y_test,
    predictions,
    labels=class_names
))


# ==========================================
# STEP 10: INCORRECT PREDICTIONS
# ==========================================

print("\n===== INCORRECTLY PREDICTED IMAGES =====")

paths_test = image_paths[test_indices]

wrong_count = 0

for actual, predicted, path in zip(
    y_test, predictions, paths_test
):

    if actual != predicted:

        print("\nActual class:", actual)
        print("Predicted class:", predicted)
        print("Image path:", path)

        wrong_count += 1

print("\nTotal incorrect predictions:", wrong_count)


# ==========================================
# STEP 11: SAVE MODEL
# ==========================================

print("\n===== SAVING MODEL =====")

model_data = {
    "svm_model": svm_model,
    "scaler": scaler,
    "class_names": class_names,
    "input_size": (224, 224)
}

joblib.dump(
    model_data,
    "mobilenet_scaled_model.pkl"
)

print("Model saved successfully!")
print("File: mobilenet_scaled_model.pkl")

print("\n===== EXPERIMENT COMPLETED =====")
