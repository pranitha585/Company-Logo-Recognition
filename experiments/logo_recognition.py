
import os
import cv2

# Path to the dataset folder
dataset_path = "dataset"

# List to store all logo images
logo_images = []

# Supported image formats
image_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# Visit each company folder
for company in os.listdir(dataset_path):

    company_path = os.path.join(dataset_path, company)

    # Check whether it is a folder
    if os.path.isdir(company_path):

        # Visit each image inside the company folder
        for filename in os.listdir(company_path):

            if filename.lower().endswith(image_extensions):

                image_path = os.path.join(company_path, filename)

                # Read the image
                image = cv2.imread(image_path)

                if image is not None:

                    # Convert image into grayscale
                    gray_image = cv2.cvtColor(
                        image, cv2.COLOR_BGR2GRAY
                    )

                    # Store company name, filename and image
                    logo_images.append(
                        (company, filename, gray_image)
                    )

                else:
                    print("Unable to read:", image_path)


# Display the results
print("\n===== DATASET LOADING =====")

print("Total images loaded:", len(logo_images))

print("\nCompany-wise image count:")

for company in os.listdir(dataset_path):

    count = 0

    for item in logo_images:
        if item[0] == company:
            count += 1

    print(company, ":", count)

print("\nAll images loaded successfully!")


# ==========================================
# STEP 5: EXTRACT ORB FEATURES
# ==========================================

# Create ORB detector
orb = cv2.ORB_create(nfeatures=1000)

# List to store extracted features
feature_data = []

print("\n===== ORB FEATURE EXTRACTION =====\n")

for company, filename, gray_image in logo_images:

    # Detect keypoints and calculate descriptors
    keypoints, descriptors = orb.detectAndCompute(
        gray_image, None
    )

    # Store the extracted features
    feature_data.append(
        (company, filename, keypoints, descriptors)
    )

    # Display number of keypoints
    print(
        company,
        filename,
        "- Keypoints:",
        len(keypoints)
    )

print("\n===== FEATURE EXTRACTION COMPLETED =====")

print("Total images processed:", len(feature_data))

print("Total feature records stored:", len(feature_data))


# ==========================================
# STEP 6: FEATURE MATCHING USING BFMATCHER
# ==========================================

# Create BFMatcher
matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

# Function to get two valid images of a company
def get_company_images(company_name):

    images = []

    for item in feature_data:

        company, filename, keypoints, descriptors = item

        if company == company_name and descriptors is not None:
            images.append(item)

    return images


# Function to compare two images
def compare_images(image1, image2):

    company1, filename1, kp1, desc1 = image1
    company2, filename2, kp2, desc2 = image2

    # Match descriptors using KNN
    matches = matcher.knnMatch(desc1, desc2, k=2)

    # Apply ratio test
    good_matches = []

    for pair in matches:

        if len(pair) == 2:

            m, n = pair

            if m.distance < 0.75 * n.distance:
                good_matches.append(m)

    print("\nComparing:", filename1, "and", filename2)

    print("Good matches:", len(good_matches))


# ==========================================
# TEST 1: SAME COMPANY
# ==========================================

print("\n===== SAME COMPANY MATCHING =====")

adidas_images = get_company_images("Adidas")

if len(adidas_images) >= 2:

    compare_images(adidas_images[0], adidas_images[1])

else:
    print("Not enough valid Adidas images!")


# ==========================================
# TEST 2: DIFFERENT COMPANIES
# ==========================================

print("\n===== DIFFERENT COMPANY MATCHING =====")

nike_images = get_company_images("Nike")

if len(adidas_images) >= 1 and len(nike_images) >= 1:

    compare_images(adidas_images[0], nike_images[0])

else:
    print("Not enough valid images for comparison!")

'''# ==========================================
# STEP 7: VISUALIZE FEATURE MATCHES
# ==========================================

# Get two Adidas images
image1 = adidas_images[0]
image2 = adidas_images[1]

# Extract image details
company1, filename1, kp1, desc1 = image1
company2, filename2, kp2, desc2 = image2

# Match features
matches = matcher.knnMatch(desc1, desc2, k=2)

# Apply ratio test
good_matches = []

for pair in matches:

    if len(pair) == 2:

        m, n = pair

        if m.distance < 0.75 * n.distance:
            good_matches.append(m)

# Draw matching points
result = cv2.drawMatches(
    cv2.cvtColor(
        next(item[2] for item in logo_images
             if item[0] == company1 and item[1] == filename1),
        cv2.COLOR_GRAY2BGR
    ),
    kp1,
    cv2.cvtColor(
        next(item[2] for item in logo_images
             if item[0] == company2 and item[1] == filename2),
        cv2.COLOR_GRAY2BGR
    ),
    kp2,
    good_matches,
    None,
    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
)

# Display the result
cv2.imshow("Adidas Feature Matching", result)

cv2.waitKey(0)
cv2.destroyAllWindows()'''


# ==========================================
# STEP 8: LOGO RECOGNITION
# ==========================================

# Read the test image
test_image_path = "test_images/nike_test.jpeg"

test_image = cv2.imread(test_image_path)

if test_image is None:
    print("Unable to read test image!")

else:

    # Convert test image into grayscale
    test_gray = cv2.cvtColor(
        test_image, cv2.COLOR_BGR2GRAY
    )

    # Extract ORB features
    test_keypoints, test_descriptors = orb.detectAndCompute(
        test_gray, None
    )

    print("\n===== INPUT IMAGE =====")
    print("Test image loaded successfully!")
    print("Keypoints detected:", len(test_keypoints))



# ==========================================
# STEP 8: COMPANY-WISE AVERAGE MATCHING
# ==========================================

# Dictionary to store company scores
company_scores = {}

# Dictionary to store image counts
company_counts = {}

print("\n===== COMPANY-WISE MATCHING =====")

# Compare test image with every dataset image
for company, filename, keypoints, descriptors in feature_data:

    if descriptors is not None and test_descriptors is not None:

        matches = matcher.knnMatch(
            test_descriptors,
            descriptors,
            k=2
        )

        good_matches = []

        # Apply ratio test
        for pair in matches:

            if len(pair) == 2:

                m, n = pair

                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)

        # Add matching score
        if company not in company_scores:
            company_scores[company] = 0
            company_counts[company] = 0

        company_scores[company] += len(good_matches)
        company_counts[company] += 1


# Calculate average matching score
average_scores = {}

print("\n===== AVERAGE MATCHING SCORES =====")

for company in company_scores:

    average = (
        company_scores[company] /
        company_counts[company]
    )

    average_scores[company] = average

    print(company, ":", round(average, 2))


# Predict company
if average_scores:

    predicted_company = max(
        average_scores,
        key=average_scores.get
    )

    print("\nPredicted Company:", predicted_company)
    print("Average Score:", round(
        average_scores[predicted_company], 2
    ))

else:

    print("Logo Not Recognized!")


# ==========================================
# STEP 9: FINAL LOGO RECOGNITION RESULT
# ==========================================

print("\n===== LOGO RECOGNITION RESULT =====")

if average_scores:

    predicted_company = max(
        average_scores,
        key=average_scores.get
    )

    highest_score = average_scores[predicted_company]

    print("Predicted Company:", predicted_company)
    print("Average Matching Score:", round(highest_score, 2))

else:

    print("Logo Not Recognized!")


# ==========================================
# STEP 10: FIND BEST MATCHING IMAGES
# ==========================================

image_scores = []

print("\n===== INDIVIDUAL IMAGE MATCHING =====")

for company, filename, keypoints, descriptors in feature_data:

    if descriptors is not None and test_descriptors is not None:

        matches = matcher.knnMatch(
            test_descriptors,
            descriptors,
            k=2
        )

        good_matches = []

        for pair in matches:

            if len(pair) == 2:

                m, n = pair

                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)

        # Store company, filename and score
        image_scores.append(
            (company, filename, len(good_matches))
        )


# Sort images by matching score
image_scores.sort(
    key=lambda x: x[2],
    reverse=True
)

# Display top 10 matching images
print("\n===== TOP 10 MATCHING IMAGES =====")

for company, filename, score in image_scores[:10]:

    print(company, "-", filename, "- Score:", score)


# ==========================================
# STEP 11: COUNT TOP MATCHING IMAGES
# ==========================================

company_match_counts = {}

for company, filename, score in image_scores[:10]:

    if company not in company_match_counts:
        company_match_counts[company] = 0

    company_match_counts[company] += 1

print("\n===== TOP 10 COMPANY COUNTS =====")

for company, count in company_match_counts.items():
    print(company, ":", count)


# ==========================================
# STEP 12: VISUALIZE ORB FEATURE MATCHING
# ==========================================

def visualize_matching(test_path, company, filename, title):

    # Read test image
    test_image = cv2.imread(test_path)

    # Read dataset image
    dataset_image_path = os.path.join(
        dataset_path, company, filename
    )

    dataset_image = cv2.imread(dataset_image_path)

    if test_image is None or dataset_image is None:
        print("Unable to load images:", title)
        return

    # Convert both images into grayscale
    test_gray = cv2.cvtColor(
        test_image, cv2.COLOR_BGR2GRAY
    )

    dataset_gray = cv2.cvtColor(
        dataset_image, cv2.COLOR_BGR2GRAY
    )

    # Extract ORB features
    kp1, desc1 = orb.detectAndCompute(test_gray, None)
    kp2, desc2 = orb.detectAndCompute(dataset_gray, None)

    if desc1 is None or desc2 is None:
        print("No features detected:", title)
        return

    # Match features
    matches = matcher.knnMatch(desc1, desc2, k=2)

    # Apply Lowe's Ratio Test
    good_matches = []

    for pair in matches:

        if len(pair) == 2:

            m, n = pair

            if m.distance < 0.75 * n.distance:
                good_matches.append(m)

    print("\n", title)
    print("Good matches:", len(good_matches))

    # Draw matching features
    result = cv2.drawMatches(
        test_image,
        kp1,
        dataset_image,
        kp2,
        good_matches,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    # Display result
    cv2.imshow(title, result)


# ==========================================
# COMPARISON 1: NIKE vs NIKE
# ==========================================

visualize_matching(
    "test_images/nike_test.jpeg",
    "Nike",
    "3.jpg",
    "Nike Test vs Nike Dataset"
)


# ==========================================
# COMPARISON 2: NIKE vs AMAZON
# ==========================================

visualize_matching(
    "test_images/nike_test.jpeg",
    "Amazon",
    "6.jpg",
    "Nike Test vs Amazon Dataset"
)


# ==========================================
# COMPARISON 3: ADIDAS vs ADIDAS
# ==========================================

visualize_matching(
    "test_images/adidas_test.jpeg",
    "Adidas",
    "13.jpg",
    "Adidas Test vs Adidas Dataset"
)


# Wait until a key is pressed
cv2.waitKey(0)

# Close all windows
cv2.destroyAllWindows()
