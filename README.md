# Company Logo Recognition System

A Company Logo Recognition System built using Machine Learning, Deep Learning, MobileNetV2, SVM, OpenCV and Python.

## Project Overview

This project identifies company logos from images and live webcam input. It recognizes logos belonging to 10 companies and identifies unrelated images as Unknown.

Once a logo is recognized, the application displays the company name, industry, description, prediction confidence, and links to the company's official website and Google search.

## Technologies Used

- Python
- Machine Learning
- Deep Learning
- TensorFlow
- MobileNetV2
- Support Vector Machine (SVM)
- OpenCV
- CustomTkinter
- NumPy
- Pillow
- Scikit-learn
- SQLite (if used in the final implementation)

## Companies Supported

1. Adidas
2. Amazon
3. Apple
4. BMW
5. Coca-Cola
6. Google
7. Microsoft
8. Nike
9. Puma
10. Samsung

The system also includes an Unknown class for unrelated images.

## Model Approach

The final recognition system uses MobileNetV2 for feature extraction and Support Vector Machine (SVM) for classification.

### Model Experimentation

Three approaches were explored during development:

- ORB – Traditional computer vision feature detection and matching.
- SIFT – Feature detection and matching.
- MobileNetV2 + SVM – Deep-learning-based feature extraction combined with machine-learning classification.

MobileNetV2 + SVM was selected for the final application.

## Features

- Live webcam logo recognition.
- Upload and recognize images.
- Recognition of 10 company logos.
- Unknown image classification.
- Prediction confidence display.
- Company information display.
- Official website links.
- Google search functionality.
- Graphical user interface built using CustomTkinter.

## Project Structure

```text
Company_Logo_Recognition/
│
├── company_logos/
├── dataset/
├── experiments/
│
├── logo_gui.py
├── test_mobilenet_scaled.py
├── check_dataset.py
├── webcam_test.py
├── mobilenet_scaled_model.pkl
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/pranitha585/Company-Logo-Recognition.git
```

### 2. Navigate to the Project Folder

```bash
cd Company-Logo-Recognition
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
python logo_gui.py
```

The application will open and allow users to recognize logos using a webcam or uploaded image.

## Model Training

To train and evaluate the MobileNetV2 + SVM model using the dataset, run:

```bash
python test_mobilenet_scaled.py
```

This generates the trained model file used by the application.

## Future Improvements

- Improve recognition under different lighting and backgrounds.
- Expand the dataset with more logo variations.
- Add support for more companies.
- Improve recognition of logos appearing on real-world objects.

## Author

Developed as a Machine Learning and Computer Vision project.