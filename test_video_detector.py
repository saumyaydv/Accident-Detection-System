# This script is a modified version of accident_detection_system.py,
# specifically configured to run detection on a pre-recorded video file.

import cv2
from ultralytics import YOLO
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.image import MIMEImage
import time
import os
import math

# --- Configuration ---

# --- Video Source ---
# Path to the test video file.
VIDEO_SOURCE = 'test_video.mp4'

# --- YOLO Model ---
MODEL_PATH = 'yolov8n.pt'  # Using a small, fast pre-trained model

# --- Location ---
# Hardcoded GPS coordinates for the alert (e.g., your college campus)
LATITUDE = 34.0522
LONGITUDE = -118.2437

# --- Alerting ---
# Email Configuration
EMAIL_SENDER = os.environ.get('EMAIL_SENDER', '')
EMAIL_PASSWORD = os.environ.get('EMAIL_PASSWORD', '')
EMAIL_RECIPIENT = os.environ.get('EMAIL_RECIPIENT', '')



# --- Detection Logic ---
ALERT_COOLDOWN_SECONDS = 10  # Shorter cooldown for testing on a video file
PROXIMITY_THRESHOLD = 50  # Pixels distance to trigger person-vehicle proximity alert
RECORD_VIDEO_ON_ALERT = False # Disabled as we are already processing a video

# --- Global Variables ---
last_alert_time = 0

def send_email_alert(image_path):
    """Sends an email alert with an attached image."""
    if not all([EMAIL_SENDER, EMAIL_PASSWORD, EMAIL_RECIPIENT]):
        print("Email configuration is incomplete. Skipping email alert.")
        return

    try:
        msg = MIMEMultipart()
        msg['From'] = EMAIL_SENDER
        msg['To'] = EMAIL_RECIPIENT
        msg['Subject'] = "Accident Alert Detected! (Test Video)"

        maps_link = f"https://www.google.com/maps?q={LATITUDE},{LONGITUDE}"
        body = f"A potential accident has been detected in the test video.\n\nLocation: {maps_link}"
        msg.attach(MIMEText(body, 'plain'))

        with open(image_path, 'rb') as f:
            img_data = f.read()
        image = MIMEImage(img_data, name=os.path.basename(image_path))
        msg.attach(image)

        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()
        server.login(EMAIL_SENDER, EMAIL_PASSWORD)
        text = msg.as_string()
        server.sendmail(EMAIL_SENDER, EMAIL_RECIPIENT, text)
        server.quit()
        print(f"Email alert sent successfully to {EMAIL_RECIPIENT}")
    except Exception as e:
        print(f"Failed to send email: {e}")





def check_for_accident(detections, class_names):
    """
    Simulates accident detection.
    An "accident" is triggered if a 'person' is very close to a 'car', 'truck', or 'bus'.
    """
    persons = []
    vehicles = []
    vehicle_classes = ['car', 'truck', 'bus']

    for r in detections:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            class_name = class_names[cls_id]
            x1, y1, x2, y2 = box.xyxy[0]
            center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2

            if class_name == 'person':
                persons.append((center_x, center_y))
            elif class_name in vehicle_classes:
                vehicles.append((center_x, center_y))

    # Check for proximity between any person and any vehicle
    for p_center_x, p_center_y in persons:
        for v_center_x, v_center_y in vehicles:
            distance = math.sqrt((p_center_x - v_center_x)**2 + (p_center_y - v_center_y)**2)
            if distance < PROXIMITY_THRESHOLD:
                return True  # Accident condition met

    return False


def main():
    global last_alert_time

    # Load the YOLO model
    model = YOLO(MODEL_PATH)
    class_names = model.names

    # Open the video source
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        print(f"Error: Could not open video source '{VIDEO_SOURCE}'")
        print("Please ensure 'test_video.mp4' is in the same directory as the script.")
        return

    # Create a directory to save incident snapshots
    if not os.path.exists('incidents'):
        os.makedirs('incidents')

    print("Processing video file. Press 'q' to exit.")

    while True:
        success, frame = cap.read()
        if not success:
            print("End of video file.")
            break

        # Run YOLO detection and get annotated frame
        annotated_frame_results = model(frame, verbose=False)
        annotated_frame = annotated_frame_results[0].plot()

        # Check for accident conditions
        accident_detected = check_for_accident(annotated_frame_results, class_names)

        # --- Alerting Logic ---
        current_time = time.time()
        if accident_detected and (current_time - last_alert_time > ALERT_COOLDOWN_SECONDS):
            last_alert_time = current_time
            print(f"--- ACCIDENT DETECTED! ---")

            # Save a snapshot of the frame
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            image_filename = f"incidents/incident_{timestamp}.jpg"
            cv2.imwrite(image_filename, annotated_frame)
            print(f"Saved incident snapshot to {image_filename}")

            # --- ALERTS DISABLED FOR TESTING ---
            # To enable, uncomment the following lines:
            # send_email_alert(image_filename)
            # send_sms_alert()
            print("Alert sending is disabled for this test script.")


        # Display accident status on the frame
        if accident_detected:
            cv2.putText(annotated_frame, "ACCIDENT DETECTED", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3, cv2.LINE_AA)

        cv2.imshow("Accident Detection on Video", annotated_frame)

        # Exit loop if 'q' is pressed
        # The waitKey delay can be adjusted. Use a small value (e.g., 1) for max speed
        # or a larger value (e.g., 25) to slow down playback.
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release resources
    cap.release()
    cv2.destroyAllWindows()
    print("Processing finished.")


if __name__ == "__main__":
    main()
