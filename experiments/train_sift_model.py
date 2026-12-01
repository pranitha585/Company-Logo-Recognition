
import os
import cv2
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.cluster import MiniBatchKMeans
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ==========================================
# STEP 1: LOAD DATASET
# ==========================================

dataset_path = "dataset"

images = []
labels = []

image_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

for company in os.listdir(dataset_path):

    company_path = os.path.join(dataset_path, company)

    if os.path.isdir(company_path):

        for filename in os.listdir(company_path):

            if filename.lower().endswith(image_extensions):

                image_path = os.path.join(company_path, filename)

                image = cv2.imread(image_path)

                if image is not None:
                    images.append(image)
                    labels.append(company)

print("===== DATASET LOADING =====")
print("Total images:", len(images))
print("Total labels:", len(labels))
print("Total companies:", len(set(labels)))

from collections import Counter

print("\n===== COMPANY DATASET DISTRIBUTION =====")

company_counts = Counter(labels)

for company, count in sorted(company_counts.items()):
    print(company, ":", count, "images")


# ==========================================
# STEP 2: SIFT FEATURE EXTRACTION
# ==========================================

sift = cv2.SIFT_create(nfeatures=1000)

feature_data = []

for image in images:

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    keypoints, descriptors = sift.detectAndCompute(gray, None)

    feature_data.append(descriptors)

valid_images = []
valid_labels = []

for i in range(len(images)):

    if feature_data[i] is not None:

        valid_images.append(images[i])
        valid_labels.append(labels[i])

    else:
        print("No SIFT features detected for image:", i)

print("\n===== SIFT EXTRACTION =====")
print("Images with features:", len(valid_images))
print("Images without features:", len(images) - len(valid_images))


# ==========================================
# STEP 3: TRAINING AND TESTING SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    valid_images,
    valid_labels,
    test_size=0.20,
    random_state=42,
    stratify=valid_labels
)

print("\n===== DATASET SPLIT =====")
print("Training images:", len(X_train))
print("Testing images:", len(X_test))


# ==========================================
# STEP 4: COLLECT TRAINING DESCRIPTORS
# ==========================================

training_descriptors = []

for image in X_train:

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    keypoints, descriptors = sift.detectAndCompute(gray, None)

    if descriptors is not None:
        training_descriptors.append(descriptors)

all_descriptors = np.vstack(training_descriptors).astype(np.float32)

print("\n===== SIFT DESCRIPTORS =====")
print("Total descriptors:", len(all_descriptors))
print("Descriptor shape:", all_descriptors.shape)


# ==========================================
# STEP 5: K-MEANS CLUSTERING
# ==========================================

k = 100

kmeans = MiniBatchKMeans(
    n_clusters=k,
    random_state=42,
    batch_size=1000,
    n_init=3
)

kmeans.fit(all_descriptors)

print("\n===== K-MEANS CLUSTERING =====")
print("K-Means completed!")
print("Number of visual words:", k)
print("Vocabulary shape:", kmeans.cluster_centers_.shape)


# ==========================================
# STEP 6: BAG OF VISUAL WORDS
# ==========================================


def create_bovw_histogram(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    keypoints, descriptors = sift.detectAndCompute(gray, None)

    histogram = np.zeros(k, dtype=np.float32)

    # Check whether descriptors exist
    if descriptors is not None and len(descriptors) > 0:

        visual_words = kmeans.predict(
            descriptors.astype(np.float32)
        )

        histogram = np.bincount(
            visual_words,
            minlength=k
        ).astype(np.float32)

        if histogram.sum() > 0:
            histogram = histogram / histogram.sum()

    return histogram


X_train_bovw = np.array([
    create_bovw_histogram(image) for image in X_train
])

X_test_bovw = np.array([
    create_bovw_histogram(image) for image in X_test
])

print("\n===== BOVW HISTOGRAMS =====")
print("Training feature shape:", X_train_bovw.shape)
print("Testing feature shape:", X_test_bovw.shape)

print("\n===== BOVW HISTOGRAM CHECK =====")

for i in range(10):
    print("Image:", i)
    print("Company:", y_train[i])
    print("Histogram:", X_train_bovw[i][:10])
    print("Unique values:", len(np.unique(X_train_bovw[i])))
    print()


# ==========================================
# STEP 7: SVM MODEL TRAINING
# ==========================================

svm_model = SVC(
    kernel="linear",
    C=1.0,
    random_state=42
)

svm_model.fit(X_train_bovw, y_train)

train_predictions = svm_model.predict(X_train_bovw)

train_accuracy = accuracy_score(y_train, train_predictions)

print("\n===== TRAINING ACCURACY =====")
print("Training Accuracy:", train_accuracy * 100, "%")

print("Training Predictions:")
for actual, predicted in zip(y_train, train_predictions):
    print("Actual:", actual, "-> Predicted:", predicted)

print("\n===== SVM TRAINING =====")
print("SVM training completed!")
print("Number of training images:", len(X_train))
print("Companies:", svm_model.classes_)


# ==========================================
# STEP 8: MODEL EVALUATION
# ==========================================

y_pred = svm_model.predict(X_test_bovw)

accuracy = accuracy_score(y_test, y_pred)

print("\n===== MODEL EVALUATION =====")
print("Model Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(
    y_test,
    y_pred,
    labels=svm_model.classes_
))

print("\n===== INDIVIDUAL PREDICTIONS =====")

for actual, predicted in zip(y_test, y_pred):

    print("Actual:", actual, "-> Predicted:", predicted)



# ==========================================
# STEP 9: SAVE TRAINED MODEL
# ==========================================

model_data = {
    "kmeans": kmeans,
    "svm_model": svm_model,
    "k": k,
    "companies": list(svm_model.classes_),
    "sift_nfeatures": 1000
}

joblib.dump(model_data, "sift_logo_model.pkl")

print("\n===== MODEL SAVING =====")
print("Trained model saved as sift_logo_model.pkl")
