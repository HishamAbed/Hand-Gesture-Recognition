
import time
import cv2
import joblib
import numpy as np
import customtkinter as ctk

from PIL import Image, ImageDraw, ImageFont
from src.hand_landmarks import HandTracker


# ==========================================
# CONFIGURATION
# ==========================================

LANDMARK_MODEL = "models/hand_landmarker.task"
CLASSIFIER_MODEL = "models/best_landmark_model.joblib"

WINDOW_WIDTH = 1200
WINDOW_HEIGHT = 750

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# Both stopped screen and camera frames use exactly the same size.
DISPLAY_WIDTH = 640
DISPLAY_HEIGHT = 480

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


# ==========================================
# FEATURE EXTRACTION
# ==========================================

def extract_landmarks(hand_landmarks):

    wrist = hand_landmarks[0]
    middle_mcp = hand_landmarks[9]

    scale = (
        (middle_mcp.x - wrist.x) ** 2
        + (middle_mcp.y - wrist.y) ** 2
        + (middle_mcp.z - wrist.z) ** 2
    ) ** 0.5

    if scale < 1e-6:
        return None

    features = []

    for landmark in hand_landmarks:
        features.extend([
            (landmark.x - wrist.x) / scale,
            (landmark.y - wrist.y) / scale,
            (landmark.z - wrist.z) / scale
        ])

    return features


# ==========================================
# HANDEDNESS CORRECTION
# ==========================================

def correct_hand_side(handedness):
    """
    MediaPipe handedness assumes a mirrored selfie image.
    The camera frame is flipped before detection, so its label
    already matches the displayed left/right hand.
    """
    return handedness or "Unknown"


# ==========================================
# MAIN APPLICATION
# ==========================================

class HandGestureApp(ctk.CTk):

    def __init__(self):

        super().__init__()

        self.title("Hand Gesture Recognition System")
        self.geometry(f"{WINDOW_WIDTH}x{WINDOW_HEIGHT}")
        self.minsize(1000, 650)
        self.configure(fg_color="#101820")

        self.camera = None
        self.tracker = None
        self.model = None

        self.running = False
        self.update_job = None
        self.camera_photo = None

        self.create_header()
        self.create_main_area()
        self.create_footer()

        self.show_camera_stopped_screen()

        self.protocol(
            "WM_DELETE_WINDOW",
            self.close_application
        )

    # ==========================================
    # HEADER
    # ==========================================

    def create_header(self):

        header = ctk.CTkFrame(
            self,
            corner_radius=15,
            fg_color="#1B2838"
        )

        header.pack(
            fill="x",
            padx=20,
            pady=(20, 10)
        )

        ctk.CTkLabel(
            header,
            text="HAND GESTURE RECOGNITION",
            font=("Arial", 27, "bold"),
            text_color="#4CC9F0"
        ).pack(pady=(18, 5))

        ctk.CTkLabel(
            header,
            text="Real-Time Hand Tracking and Gesture Classification",
            font=("Arial", 13),
            text_color="#AAB7C4"
        ).pack(pady=(0, 18))

    # ==========================================
    # MAIN AREA
    # ==========================================

    def create_main_area(self):

        main = ctk.CTkFrame(
            self,
            fg_color="transparent"
        )

        main.pack(
            fill="both",
            expand=True,
            padx=20,
            pady=10
        )

        main.grid_columnconfigure(0, weight=3)
        main.grid_columnconfigure(1, weight=2)
        main.grid_rowconfigure(0, weight=1)

        # CAMERA PANEL

        camera_panel = ctk.CTkFrame(
            main,
            corner_radius=15,
            fg_color="#1B2838"
        )

        camera_panel.grid(
            row=0,
            column=0,
            sticky="nsew",
            padx=(0, 10)
        )

        ctk.CTkLabel(
            camera_panel,
            text="LIVE CAMERA",
            font=("Arial", 19, "bold"),
            text_color="#4CC9F0"
        ).pack(pady=15)

        self.camera_label = ctk.CTkLabel(
            camera_panel,
            text="",
            fg_color="#A51D2D",
            corner_radius=12
        )

        self.camera_label.pack(
            fill="both",
            expand=True,
            padx=15,
            pady=15
        )

        # RESULTS PANEL

        info_panel = ctk.CTkFrame(
            main,
            corner_radius=15,
            fg_color="#1B2838"
        )

        info_panel.grid(
            row=0,
            column=1,
            sticky="nsew",
            padx=(10, 0)
        )

        ctk.CTkLabel(
            info_panel,
            text="DETECTION RESULTS",
            font=("Arial", 19, "bold"),
            text_color="#4CC9F0"
        ).pack(pady=(25, 20))

        self.hand_value = self.create_info_card(
            info_panel,
            "HAND SIDE",
            "Not Detected"
        )

        self.gesture_value = self.create_info_card(
            info_panel,
            "DETECTED GESTURE",
            "Waiting..."
        )

        self.hands_value = self.create_info_card(
            info_panel,
            "HANDS DETECTED",
            "0"
        )

        # CONTROLS

        controls = ctk.CTkFrame(
            info_panel,
            fg_color="transparent"
        )

        controls.pack(
            fill="x",
            padx=20,
            pady=25
        )

        self.start_button = ctk.CTkButton(
            controls,
            text="START CAMERA",
            height=48,
            corner_radius=10,
            font=("Arial", 14, "bold"),
            fg_color="#087F8C",
            hover_color="#06636D",
            command=self.start_camera
        )

        self.start_button.pack(
            fill="x",
            pady=8
        )

        self.stop_button = ctk.CTkButton(
            controls,
            text="STOP CAMERA",
            height=48,
            corner_radius=10,
            font=("Arial", 14, "bold"),
            fg_color="#A83232",
            hover_color="#7A2020",
            command=self.stop_camera,
            state="disabled"
        )

        self.stop_button.pack(
            fill="x",
            pady=8
        )

        self.status_label = ctk.CTkLabel(
            info_panel,
            text="CAMERA STOPPED",
            font=("Arial", 12, "bold"),
            text_color="#FF5555"
        )

        self.status_label.pack(pady=(5, 15))

    # ==========================================
    # INFORMATION CARDS
    # ==========================================

    def create_info_card(self, parent, title, initial_value):

        card = ctk.CTkFrame(
            parent,
            corner_radius=12,
            fg_color="#26384A"
        )

        card.pack(
            fill="x",
            padx=20,
            pady=10
        )

        ctk.CTkLabel(
            card,
            text=title,
            font=("Arial", 12, "bold"),
            text_color="#AAB7C4"
        ).pack(
            anchor="w",
            padx=15,
            pady=(12, 3)
        )

        value = ctk.CTkLabel(
            card,
            text=initial_value,
            font=("Arial", 20, "bold"),
            text_color="#FFFFFF"
        )

        value.pack(
            anchor="w",
            padx=15,
            pady=(3, 12)
        )

        return value

    # ==========================================
    # FOOTER
    # ==========================================

    def create_footer(self):

        footer = ctk.CTkLabel(
            self,
            text="Pattern Recognition Project | Hand Gesture Recognition System",
            font=("Arial", 11),
            text_color="#8293A5"
        )

        footer.pack(pady=(5, 15))

    # ==========================================
    # CAMERA STOPPED SCREEN
    # ==========================================

    def show_camera_stopped_screen(self):

        image = Image.new(
            "RGB",
            (DISPLAY_WIDTH, DISPLAY_HEIGHT),
            "#A51D2D"
        )

        draw = ImageDraw.Draw(image)

        try:
            font = ImageFont.truetype(
                "arialbd.ttf",
                36
            )
        except OSError:
            font = ImageFont.load_default()

        message = "CAMERA STOPPED"

        bbox = draw.textbbox(
            (0, 0),
            message,
            font=font
        )

        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]

        x = (DISPLAY_WIDTH - text_width) // 2
        y = (DISPLAY_HEIGHT - text_height) // 2

        draw.text(
            (x, y),
            message,
            fill="white",
            font=font
        )

        self.camera_photo = ctk.CTkImage(
            light_image=image,
            dark_image=image,
            size=(DISPLAY_WIDTH, DISPLAY_HEIGHT)
        )

        self.camera_label.configure(
            image=self.camera_photo,
            text="",
            fg_color="#A51D2D"
        )

        self.camera_label.image = self.camera_photo

    # ==========================================
    # INITIALIZE MODELS ONCE
    # ==========================================

    def initialize_models(self):

        if self.model is None:

            saved_model = joblib.load(CLASSIFIER_MODEL)
            self.model = saved_model["model"]

        if self.tracker is None:

            self.tracker = HandTracker(LANDMARK_MODEL)

    # ==========================================
    # START CAMERA
    # ==========================================

    def start_camera(self):

        if self.running:
            return

        try:

            self.status_label.configure(
                text="INITIALIZING CAMERA...",
                text_color="#F0B44D"
            )

            self.start_button.configure(
                state="disabled"
            )

            self.update_idletasks()

            self.initialize_models()

            # Release any previous camera instance first.
            self.release_camera()

            self.camera = cv2.VideoCapture(
                0,
                cv2.CAP_DSHOW
            )

            if not self.camera.isOpened():

                self.camera.release()

                self.camera = cv2.VideoCapture(0)

            if not self.camera.isOpened():

                self.release_camera()

                raise RuntimeError(
                    "Could not open webcam. Check camera permissions."
                )

            self.camera.set(
                cv2.CAP_PROP_FRAME_WIDTH,
                CAMERA_WIDTH
            )

            self.camera.set(
                cv2.CAP_PROP_FRAME_HEIGHT,
                CAMERA_HEIGHT
            )

            self.camera.set(
                cv2.CAP_PROP_BUFFERSIZE,
                1
            )

            # Check that the camera can actually provide a frame.
            success, test_frame = self.camera.read()

            if not success or test_frame is None:

                self.release_camera()

                raise RuntimeError(
                    "Camera opened but could not read a frame."
                )

            self.running = True

            self.start_button.configure(
                state="disabled"
            )

            self.stop_button.configure(
                state="normal"
            )

            self.status_label.configure(
                text="CAMERA RUNNING",
                text_color="#43D17D"
            )

            self.update_camera()

        except Exception as error:

            print("Camera startup error:", repr(error))

            self.running = False
            self.release_camera()

            self.start_button.configure(
                state="normal"
            )

            self.stop_button.configure(
                state="disabled"
            )

            self.show_camera_stopped_screen()

            self.status_label.configure(
                text="CAMERA START FAILED",
                text_color="#FF5555"
            )

    # ==========================================
    # DISPLAY CAMERA FRAME
    # ==========================================

    def display_frame(self, frame):

        frame_rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        image = Image.fromarray(frame_rgb)

        # Force every camera image to the same dimensions
        # as the stopped-screen image.
        image = image.resize(
            (DISPLAY_WIDTH, DISPLAY_HEIGHT),
            Image.Resampling.LANCZOS
        )

        if self.camera_photo is None:

            self.camera_photo = ctk.CTkImage(
                light_image=image,
                dark_image=image,
                size=(DISPLAY_WIDTH, DISPLAY_HEIGHT)
            )

        else:

            self.camera_photo.configure(
                light_image=image,
                dark_image=image,
                size=(DISPLAY_WIDTH, DISPLAY_HEIGHT)
            )

        self.camera_label.configure(
            image=self.camera_photo,
            text="",
            fg_color="#1B2838"
        )

        self.camera_label.image = self.camera_photo

    # ==========================================
    # CAMERA UPDATE LOOP
    # ==========================================

    def update_camera(self):

        if not self.running or self.camera is None:
            return

        try:

            success, frame = self.camera.read()

            if not success or frame is None:

                raise RuntimeError(
                    "Could not read webcam frame."
                )

            frame = cv2.flip(frame, 1)

            timestamp_ms = (
                time.monotonic_ns() // 1_000_000
            )

            result = self.tracker.detect(
                frame,
                timestamp_ms
            )

            frame = self.tracker.draw(
                frame,
                result
            )

            detected_hands = 0

            hand_names = []
            gesture_names = []

            if result.hand_landmarks:

                for index, hand in enumerate(
                    result.hand_landmarks
                ):

                    features = extract_landmarks(hand)

                    if features is None:
                        continue

                    input_data = np.array(
                        features,
                        dtype=np.float32
                    ).reshape(1, -1)

                    prediction = self.model.predict(
                        input_data
                    )[0]

                    original_side = "Unknown"

                    if index < len(result.handedness):

                        original_side = (
                            result.handedness[index][0].category_name
                        )

                    handedness = correct_hand_side(
                        original_side
                    )

                    detected_hands += 1

                    hand_names.append(handedness)
                    gesture_names.append(str(prediction))

                    text_y = 40 + (
                        detected_hands - 1
                    ) * 75

                    cv2.putText(
                        frame,
                        f"{handedness}: {prediction}",
                        (20, text_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.85,
                        (0, 255, 0),
                        2
                    )

            if detected_hands > 0:

                self.hand_value.configure(
                    text="\n".join(hand_names)
                )

                self.gesture_value.configure(
                    text="\n".join(gesture_names)
                )

            else:

                self.hand_value.configure(
                    text="Not Detected"
                )

                self.gesture_value.configure(
                    text="Waiting..."
                )

            self.hands_value.configure(
                text=str(detected_hands)
            )

            self.display_frame(frame)

            if self.running:

                self.update_job = self.after(
                    20,
                    self.update_camera
                )

        except Exception as error:

            print("Camera update error:", repr(error))

            self.stop_camera()

            self.status_label.configure(
                text="CAMERA ERROR",
                text_color="#FF5555"
            )

    # ==========================================
    # RELEASE CAMERA
    # ==========================================

    def release_camera(self):

        if self.camera is not None:

            try:
                self.camera.release()
            except Exception as error:
                print("Camera release error:", error)

            self.camera = None

    # ==========================================
    # STOP CAMERA
    # ==========================================

    def stop_camera(self):

        self.running = False

        if self.update_job is not None:

            try:
                self.after_cancel(
                    self.update_job
                )
            except Exception:
                pass

            self.update_job = None

        self.release_camera()

        self.show_camera_stopped_screen()

        self.hand_value.configure(
            text="Not Detected"
        )

        self.gesture_value.configure(
            text="Waiting..."
        )

        self.hands_value.configure(
            text="0"
        )

        self.start_button.configure(
            state="normal"
        )

        self.stop_button.configure(
            state="disabled"
        )

        self.status_label.configure(
            text="CAMERA STOPPED",
            text_color="#FF5555"
        )

    # ==========================================
    # CLOSE APPLICATION
    # ==========================================

    def close_application(self):

        self.running = False

        if self.update_job is not None:

            try:
                self.after_cancel(
                    self.update_job
                )
            except Exception:
                pass

            self.update_job = None

        self.release_camera()

        if self.tracker is not None:

            try:
                self.tracker.close()
            except Exception as error:
                print("Tracker cleanup error:", error)

            self.tracker = None

        self.camera_photo = None

        self.destroy()


# ==========================================
# APPLICATION ENTRY POINT
# ==========================================

if __name__ == "__main__":

    app = HandGestureApp()
    app.mainloop()
