
import cv2
import numpy as np
import joblib

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Load the trained SVM model and scaler
print("Loading saved model...")

model_data = joblib.load("mobilenet_scaled_model.pkl")

svm_model = model_data["svm_model"]
scaler = model_data["scaler"]
class_names = model_data["class_names"]

print("Saved model loaded successfully!")

# Load MobileNetV2 for feature extraction
mobilenet = MobileNetV2(
    weights="imagenet",
    include_top=False,
    pooling="avg",
    input_shape=(224, 224, 3)
)

print("MobileNetV2 loaded successfully!")


# Extract features from captured image
def extract_features(image):

    height, width = image.shape[:2]

    # Preserve aspect ratio
    scale = min(224 / width, 224 / height)

    new_width = int(width * scale)
    new_height = int(height * scale)

    resized = cv2.resize(image, (new_width, new_height))

    # Create grey background
    canvas = np.full(
        (224, 224, 3),
        127,
        dtype=np.uint8
    )

    # Place image in the centre
    x_offset = (224 - new_width) // 2
    y_offset = (224 - new_height) // 2

    canvas[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = resized

    # Convert BGR to RGB
    image = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)

    # MobileNetV2 preprocessing
    image = preprocess_input(
        np.expand_dims(image.astype("float32"), axis=0)
    )

    features = mobilenet.predict(image, verbose=0)[0]

    return features


# Start laptop webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Cannot access webcam!")
    exit()

print("\nWebcam started!")
print("Press SPACE to capture a logo.")
print("Press Q to quit.")

result_text = "Press SPACE to capture"

while True:

    ret, frame = camera.read()

    if not ret:
        print("Cannot read webcam frame!")
        break

    display_frame = frame.copy()

    cv2.putText(
        display_frame,
        result_text,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.putText(
        display_frame,
        "SPACE: Capture | Q: Quit",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.imshow("Company Logo Recognition", display_frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord(' '):

        cv2.imwrite("adidas_webcam_capture.jpg", frame)
        print("Webcam image saved!")

        # Extract features
        features = extract_features(frame)

        features = scaler.transform(
            features.reshape(1, -1)
        )

        # Get probabilities
        probabilities = svm_model.predict_proba(features)[0]

        # Get the two highest probabilities
        top_two = np.argsort(probabilities)[-2:][::-1]

        first_company = class_names[top_two[0]]
        first_confidence = probabilities[top_two[0]] * 100

        second_company = class_names[top_two[1]]
        second_confidence = probabilities[top_two[1]] * 100

        difference = first_confidence - second_confidence

        # Display recognition result
        print("\n===== RECOGNITION RESULT =====")

        print("First prediction:", first_company)
        print("First confidence:", round(first_confidence, 2), "%")

        print("Second prediction:", second_company)
        print("Second confidence:", round(second_confidence, 2), "%")

        print("Confidence difference:", round(difference, 2), "%")

        result_text = f"{first_company} - {first_confidence:.2f}%"

    elif key == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()

print("\nWebcam closed!")
