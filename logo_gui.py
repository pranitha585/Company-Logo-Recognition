import customtkinter as ctk
from tkinter import filedialog, messagebox
from PIL import Image
import cv2
import numpy as np
import joblib
import webbrowser
import os
from urllib.parse import quote_plus

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# ==========================================
# 1. LOAD TRAINED MODEL
# ==========================================

saved_model = joblib.load("mobilenet_scaled_model.pkl")

svm_model = saved_model["svm_model"]
scaler = saved_model["scaler"]
class_names = saved_model["class_names"]


# Load MobileNetV2 feature extractor
feature_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    pooling="avg",
    input_shape=(224, 224, 3)
)


# ==========================================
# 2. COMPANY INFORMATION
# ==========================================

companies = {
    "Adidas": (
        "Sportswear",
        "https://www.adidas.com",
        "German sportswear and footwear company."
    ),
    "Amazon": (
        "E-commerce",
        "https://www.amazon.com",
        "Global e-commerce and cloud computing company."
    ),
    "Apple": (
        "Technology",
        "https://www.apple.com",
        "Technology company known for iPhones, Macs and other devices."
    ),
    "BMW": (
        "Automotive",
        "https://www.bmw.com",
        "German luxury automobile and motorcycle manufacturer."
    ),
    "Coca-Cola": (
        "Beverages",
        "https://www.coca-cola.com",
        "Global beverage company known for Coca-Cola."
    ),
    "Google": (
        "Technology",
        "https://www.google.com",
        "Technology company known for its search engine and digital services."
    ),
    "Microsoft": (
        "Software",
        "https://www.microsoft.com",
        "Technology company known for Windows and Microsoft Office."
    ),
    "Nike": (
        "Sportswear",
        "https://www.nike.com",
        "Sportswear and footwear company."
    ),
    "Puma": (
        "Sportswear",
        "https://www.puma.com",
        "German sportswear and footwear company."
    ),
    "Samsung": (
        "Electronics",
        "https://www.samsung.com",
        "Electronics and technology company."
    )
}


# ==========================================
# 3. IMAGE PROCESSING AND PREDICTION
# ==========================================

def extract_features(frame):

    height, width = frame.shape[:2]

    scale = min(224 / width, 224 / height)

    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))

    resized = cv2.resize(
        frame,
        (new_width, new_height)
    )

    canvas = np.full(
        (224, 224, 3),
        127,
        dtype=np.uint8
    )

    x = (224 - new_width) // 2
    y = (224 - new_height) // 2

    canvas[
        y:y + new_height,
        x:x + new_width
    ] = resized

    rgb_image = cv2.cvtColor(
        canvas,
        cv2.COLOR_BGR2RGB
    )

    image = np.expand_dims(
        rgb_image.astype(np.float32),
        axis=0
    )

    image = preprocess_input(image)

    features = feature_model.predict(
        image,
        verbose=0
    )

    features = scaler.transform(features)

    return features


def recognize_logo(frame):

    features = extract_features(frame)

    probabilities = svm_model.predict_proba(features)[0]

    best_index = np.argmax(probabilities)

    company = class_names[best_index]

    confidence = probabilities[best_index] * 100

    return company, confidence


# ==========================================
# 4. APPLICATION SETTINGS
# ==========================================

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

app = ctk.CTk()

app.title("Company Logo Recognition System")
app.geometry("1100x750")
app.minsize(950, 650)

cap = None
current_frame = None
camera_running = False

preview_image = None
result_image = None

current_company = None
camera_after_id = None


# ==========================================
# 5. MAIN HEADING
# ==========================================

heading = ctk.CTkLabel(
    app,
    text="COMPANY LOGO RECOGNITION SYSTEM",
    font=("Arial", 26, "bold")
)

heading.pack(pady=(20, 5))


subtitle = ctk.CTkLabel(
    app,
    text="Identify company logos using computer vision",
    font=("Arial", 14),
    text_color="gray"
)

subtitle.pack(pady=5)


# ==========================================
# 6. MAIN CONTAINER
# ==========================================

main_frame = ctk.CTkFrame(
    app,
    fg_color="transparent"
)

main_frame.pack(
    fill="both",
    expand=True,
    padx=20,
    pady=15
)


# ==========================================
# 7. LEFT SECTION - IMAGE INPUT
# ==========================================

camera_frame = ctk.CTkFrame(
    main_frame,
    corner_radius=15
)

camera_frame.pack(
    side="left",
    fill="both",
    expand=True,
    padx=8,
    pady=8
)


camera_title = ctk.CTkLabel(
    camera_frame,
    text="Camera / Image Input",
    font=("Arial", 20, "bold")
)

camera_title.pack(pady=20)


preview_label = ctk.CTkLabel(
    camera_frame,
    text="Start the camera or upload an image",
    width=420,
    height=280,
    fg_color="#303030",
    corner_radius=10
)

preview_label.pack(
    padx=15,
    pady=15,
    fill="both",
    expand=True
)


camera_status = ctk.CTkLabel(
    camera_frame,
    text="Camera is not started",
    font=("Arial", 12),
    text_color="gray"
)

camera_status.pack(pady=5)


# ==========================================
# 8. DISPLAY IMAGE FUNCTION
# ==========================================

def display_preview(frame):

    global preview_image

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    image = Image.fromarray(rgb)

    image.thumbnail((420, 280))

    preview_image = ctk.CTkImage(
        light_image=image,
        dark_image=image,
        size=image.size
    )

    preview_label.configure(
        image=preview_image,
        text=""
    )


def display_company_logo(company):

    global result_image

    logo_folder = "company_logos"
    extensions = [".png", ".jpg", ".jpeg", ".bmp"]
    logo_path = None

    for extension in extensions:
        possible_path = os.path.join(
            logo_folder,
            company + extension
        )
        if os.path.exists(possible_path):
            logo_path = possible_path
            break

    if logo_path is None:
        result_image = None
        logo_label.configure(
            image=None,
            text=f"{company} logo image not found"
        )
        return

    image = Image.open(logo_path).convert("RGBA")
    image.thumbnail((220, 160))

    result_image = ctk.CTkImage(
        light_image=image,
        dark_image=image,
        size=image.size
    )

    logo_label.configure(
        image=result_image,
        text=""
    )


def display_unknown_logo():

    global result_image

    result_image = None
    logo_label.configure(
        image=None,
        text="Logo Not Recognized"
    )


# ==========================================
# 9. CAMERA FUNCTIONS
# ==========================================

def start_camera():

    global cap, camera_running

    if camera_running:
        return

    if cap is None or not cap.isOpened():

        cap = cv2.VideoCapture(0)

    if not cap.isOpened():

        camera_status.configure(
            text="Camera not available",
            text_color="red"
        )

        messagebox.showerror(
            "Camera Error",
            "Unable to access webcam. Check camera permissions."
        )

        return

    camera_running = True

    camera_status.configure(
        text="Camera is running",
        text_color="#2ECC71"
    )

    update_camera()


def update_camera():

    global current_frame, camera_after_id

    if not camera_running:
        return

    ret, frame = cap.read()

    if ret:

        current_frame = frame.copy()

        display_preview(frame)

    camera_after_id = app.after(
        20,
        update_camera
    )


def stop_camera_preview():

    global camera_running, camera_after_id

    camera_running = False

    if camera_after_id is not None:

        app.after_cancel(camera_after_id)

        camera_after_id = None


# ==========================================
# 10. RECOGNITION FUNCTION
# ==========================================


def show_recognition_result():

    global current_company

    if current_frame is None:
        messagebox.showwarning(
            "Warning",
            "Please capture or upload an image first!"
        )
        return

    try:

        # Check image brightness
        gray_image = cv2.cvtColor(
            current_frame,
            cv2.COLOR_BGR2GRAY
        )

        brightness = np.mean(gray_image)

        # Reject completely dark images
        if brightness < 35:

            current_company = None
            display_unknown_logo()

            company_name.configure(
                text="Company: Unknown",
                text_color="#E74C3C"
            )

            industry_label.configure(
                text="Industry: --"
            )

            description_label.configure(
                text="No recognizable logo detected. Please try another image."
            )

            status_label.configure(
                text="Unknown - Image is too dark",
                text_color="#E74C3C"
            )

            return

        # Perform logo recognition
        company, confidence = recognize_logo(current_frame)

        if company == "Unknown":

            current_company = None
            display_unknown_logo()

            company_name.configure(
                text="Company: Unknown",
                text_color="#E74C3C"
            )

            industry_label.configure(
                text="Industry: --"
            )

            description_label.configure(
                text="This logo is not in our company database."
            )

            status_label.configure(
                text=f"Logo Not Recognized ({confidence:.2f}%)",
                text_color="#E74C3C"
            )

        else:

            current_company = company
            display_company_logo(company)

            industry, website, description = companies[company]

            company_name.configure(
                text=f"Company: {company}",
                text_color="#2ECC71"
            )

            industry_label.configure(
                text=f"Industry: {industry}"
            )

            description_label.configure(
                text=description
            )

            status_label.configure(
                text=f"Recognition Confidence: {confidence:.2f}%",
                text_color="#3498DB"
            )

    except Exception as e:

        messagebox.showerror(
            "Recognition Error",
            str(e)
        )



# ==========================================
# 11. CAPTURE IMAGE FUNCTION
# ==========================================

def capture_logo():

    global current_frame

    if current_frame is None:

        messagebox.showwarning(
            "Warning",
            "Please start the camera first!"
        )

        return

    stop_camera_preview()

    cv2.imwrite(
        "captured_logo.jpg",
        current_frame
    )

    display_preview(current_frame)

    camera_status.configure(
        text="Image captured successfully!",
        text_color="#2ECC71"
    )

    show_recognition_result()


# ==========================================
# 12. UPLOAD IMAGE FUNCTION
# ==========================================

def upload_image():

    global current_frame

    file_path = filedialog.askopenfilename(
        title="Select a Company Logo",
        filetypes=[
            ("Image Files", "*.png *.jpg *.jpeg *.bmp"),
            ("All Files", "*.*")
        ]
    )

    if not file_path:
        return

    try:

        stop_camera_preview()

        image = cv2.imread(file_path)

        if image is None:

            raise ValueError("Unable to read the selected image.")

        current_frame = image.copy()

        display_preview(current_frame)

        camera_status.configure(
            text="Image uploaded successfully!",
            text_color="#2ECC71"
        )

        show_recognition_result()

    except Exception as e:

        messagebox.showerror(
            "Image Error",
            str(e)
        )


# ==========================================
# 13. LEFT SECTION BUTTONS
# ==========================================

button_frame = ctk.CTkFrame(
    camera_frame,
    fg_color="transparent"
)

button_frame.pack(pady=20)


start_button = ctk.CTkButton(
    button_frame,
    text="Start Camera",
    width=125,
    height=40,
    command=start_camera
)

start_button.grid(
    row=0,
    column=0,
    padx=5,
    pady=5
)


capture_button = ctk.CTkButton(
    button_frame,
    text="Capture & Recognize",
    width=155,
    height=40,
    command=capture_logo
)

capture_button.grid(
    row=0,
    column=1,
    padx=5,
    pady=5
)


upload_button = ctk.CTkButton(
    button_frame,
    text="Upload Image",
    width=125,
    height=40,
    command=upload_image
)

upload_button.grid(
    row=1,
    column=0,
    columnspan=2,
    padx=5,
    pady=8
)


# ==========================================
# 14. RIGHT SECTION - RESULTS
# ==========================================

result_frame = ctk.CTkFrame(
    main_frame,
    corner_radius=15
)

result_frame.pack(
    side="right",
    fill="both",
    expand=True,
    padx=8,
    pady=8
)


result_title = ctk.CTkLabel(
    result_frame,
    text="Recognition Result",
    font=("Arial", 20, "bold")
)

result_title.pack(pady=20)


logo_label = ctk.CTkLabel(
    result_frame,
    text="Detected Image",
    width=180,
    height=130,
    fg_color="#303030",
    corner_radius=10
)

logo_label.pack(pady=10)


company_name = ctk.CTkLabel(
    result_frame,
    text="Company: Not recognized yet",
    font=("Arial", 17, "bold"),
    wraplength=400
)

company_name.pack(pady=12)


industry_label = ctk.CTkLabel(
    result_frame,
    text="Industry: --",
    font=("Arial", 15)
)

industry_label.pack(pady=8)


description_label = ctk.CTkLabel(
    result_frame,
    text="Company description will appear here.",
    font=("Arial", 13),
    wraplength=380
)

description_label.pack(pady=10)


status_label = ctk.CTkLabel(
    result_frame,
    text="Waiting for a logo...",
    font=("Arial", 14),
    text_color="#3498DB"
)

status_label.pack(pady=15)


# ==========================================
# 15. WEBSITE AND GOOGLE SEARCH
# ==========================================

def open_website():

    if current_company is None:

        messagebox.showwarning(
            "Warning",
            "No recognized company available."
        )

        return

    website = companies[current_company][1]

    webbrowser.open(website)


def search_google():

    if current_company is None:

        messagebox.showwarning(
            "Warning",
            "No recognized company available."
        )

        return

    search_url = (
        "https://www.google.com/search?q="
        + quote_plus(current_company + " company logo")
    )

    webbrowser.open(search_url)


result_button_frame = ctk.CTkFrame(
    result_frame,
    fg_color="transparent"
)

result_button_frame.pack(pady=15)


website_button = ctk.CTkButton(
    result_button_frame,
    text="Official Website",
    width=150,
    command=open_website
)

website_button.grid(
    row=0,
    column=0,
    padx=5,
    pady=5
)


google_button = ctk.CTkButton(
    result_button_frame,
    text="Search on Google",
    width=150,
    command=search_google
)

google_button.grid(
    row=1,
    column=0,
    padx=5,
    pady=5
)


# ==========================================
# 16. CLOSE APPLICATION
# ==========================================

def close_app():

    global camera_running

    stop_camera_preview()

    if cap is not None:

        cap.release()

    app.destroy()


app.protocol(
    "WM_DELETE_WINDOW",
    close_app
)


# ==========================================
# 17. RUN APPLICATION
# ==========================================

app.mainloop()
