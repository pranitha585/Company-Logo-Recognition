
import os
import cv2

# Dataset location
dataset_path = "dataset"

# Supported image formats
image_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# Store images and their company names
images = []
labels = []

print("===== LOADING ML DATASET =====")

# Visit each company folder
for company in os.listdir(dataset_path):

    company_path = os.path.join(dataset_path, company)

    if os.path.isdir(company_path):

        count = 0

        for filename in os.listdir(company_path):

            if filename.lower().endswith(image_extensions):

                image_path = os.path.join(
                    company_path, filename
                )

                image = cv2.imread(image_path)

                if image is not None:

                    images.append(image)
                    labels.append(company)

                    count += 1

        print(company, ":", count, "images")

print("\n===== DATASET SUMMARY =====")

print("Total images:", len(images))
print("Total labels:", len(labels))
print("Total companies:", len(set(labels)))


# =====================================
# STEP 2: ORB FEATURE EXTRACTION
# =====================================

orb = cv2.ORB_create(nfeatures=1000)

feature_data = []

print("\n===== ORB FEATURE EXTRACTION =====")

for i in range(len(images)):

    # Convert image to grayscale
    gray = cv2.cvtColor(images[i], cv2.COLOR_BGR2GRAY)

    # Extract keypoints and descriptors
    keypoints, descriptors = orb.detectAndCompute(gray, None)

    if descriptors is not None:

        feature_data.append(descriptors)

        print(labels[i], ":", len(keypoints), "keypoints")

    else:

        feature_data.append(None)

        print(labels[i], ": No features detected")

print("\n===== FEATURE EXTRACTION SUMMARY =====")

print("Total images:", len(images))
print("Images with features:", sum(d is not None for d in feature_data))
print("Images without features:", sum(d is None for d in feature_data))


# =====================================
# STEP 3: TRAINING AND TESTING SPLIT
# =====================================

from sklearn.model_selection import train_test_split

# Store valid images and their labels
valid_images = []
valid_labels = []

for i in range(len(images)):

    if feature_data[i] is not None:

        valid_images.append(images[i])
        valid_labels.append(labels[i])

print("\n===== VALID DATASET =====")

print("Images with features:", len(valid_images))
print("Images without features:", len(images) - len(valid_images))

# Split images into training and testing sets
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
print("Training labels:", len(y_train))
print("Testing labels:", len(y_test))


# =====================================
# STEP 4: COLLECT TRAINING DESCRIPTORS
# =====================================

training_descriptors = []

print("\n===== COLLECTING TRAINING DESCRIPTORS =====")

for image in X_train:

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    keypoints, descriptors = orb.detectAndCompute(gray, None)

    if descriptors is not None:

        training_descriptors.append(descriptors)

# Combine descriptors from all training images
import numpy as np

all_descriptors = np.vstack(training_descriptors)

print("Training images:", len(X_train))
print("Total ORB descriptors:", len(all_descriptors))
print("Descriptor shape:", all_descriptors.shape)


# =====================================
# STEP 5: K-MEANS CLUSTERING
# =====================================

from sklearn.cluster import MiniBatchKMeans

print("\n===== K-MEANS CLUSTERING =====")

# Number of visual words
k = 100

# Create K-Means model
kmeans = MiniBatchKMeans(
    n_clusters=k,
    random_state=42,
    batch_size=1000,
    n_init=3
)

# Train K-Means using training descriptors
kmeans.fit(all_descriptors.astype(np.float32))

print("K-Means clustering completed!")
print("Number of visual words:", k)
print("Vocabulary shape:", kmeans.cluster_centers_.shape)


# =====================================
# STEP 6: CREATE BOVW HISTOGRAMS
# =====================================

def create_bovw_histogram(image):

    # Convert image to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Extract ORB descriptors
    keypoints, descriptors = orb.detectAndCompute(gray, None)

    # Create an empty histogram
    histogram = np.zeros(k, dtype=np.float32)

    if descriptors is not None:

        # Assign descriptors to visual words
        visual_words = kmeans.predict(
            descriptors.astype(np.float32)
        )

        # Count occurrences of each visual word
        histogram = np.bincount(
            visual_words,
            minlength=k
        ).astype(np.float32)

        # Normalize histogram
        histogram = histogram / histogram.sum()

    return histogram


print("\n===== CREATING BOVW HISTOGRAMS =====")

# Convert training images
X_train_bovw = np.array([
    create_bovw_histogram(image) for image in X_train
])

# Convert testing images
X_test_bovw = np.array([
    create_bovw_histogram(image) for image in X_test
])

print("Training feature shape:", X_train_bovw.shape)
print("Testing feature shape:", X_test_bovw.shape)


# =====================================
# STEP 7: TRAIN SVM CLASSIFIER
# =====================================

from sklearn.svm import SVC

print("\n===== SVM MODEL TRAINING =====")

# Create SVM classifier
svm_model = SVC(
    kernel="linear",
    C=1.0,
    random_state=42
)

# Train the model
svm_model.fit(X_train_bovw, y_train)

print("SVM training completed!")
print("Number of training images:", len(X_train_bovw))
print("Number of companies:", len(svm_model.classes_))
print("Companies:", svm_model.classes_)


# =====================================
# STEP 8: MODEL EVALUATION
# =====================================

from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

print("\n===== MODEL EVALUATION =====")

# Predict company names for testing images
y_pred = svm_model.predict(X_test_bovw)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")

# Classification report
print("\n===== CLASSIFICATION REPORT =====")

print(classification_report(
    y_test,
    y_pred,
    labels=svm_model.classes_,
    zero_division=0
))

# Confusion matrix
print("\n===== CONFUSION MATRIX =====")

print(confusion_matrix(
    y_test,
    y_pred,
    labels=svm_model.classes_
))


# =====================================
# STEP 9: PREDICTION DIAGNOSTICS
# =====================================

from collections import Counter

print("\n===== ACTUAL TEST LABELS =====")
print(Counter(y_test))

print("\n===== PREDICTED LABELS =====")
print(Counter(y_pred))

print("\n===== INDIVIDUAL PREDICTIONS =====")

for actual, predicted in zip(y_test, y_pred):

    print("Actual:", actual, "| Predicted:", predicted)
