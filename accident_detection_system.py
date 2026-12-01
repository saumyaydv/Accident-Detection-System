import cv2
from ultralytics import YOLO
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.image import MIMEImage
from twilio.rest import Client
import time
import os
import math

# --- Configuration ---

# --- Video Source ---
# Use 0 for webcam or provide a path to a video file
VIDEO_SOURCE = 0  # Or "path/to/your/accident_video.mp4"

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
ALERT_COOLDOWN_SECONDS = 60  # Wait 60 seconds before sending another alert
PROXIMITY_THRESHOLD = 50  # Pixels distance to trigger person-vehicle proximity alert
RECORD_VIDEO_ON_ALERT = True # Set to True to record video clips of incidents
RECORDING_SECONDS = 10 # Duration of the recorded video clip in seconds

# --- Global Variables ---
last_alert_time = 0
video_writer = None
recording_end_time = 0


def send_email_alert(image_path):
    """Sends an email alert with an attached image."""
    if any(val.startswith('your_') or not val for val in [EMAIL_SENDER, EMAIL_PASSWORD, EMAIL_RECIPIENT]):
        print("Email configuration is incomplete. Skipping email alert.")
        return

    try:
        msg = MIMEMultipart()
        msg['From'] = EMAIL_SENDER
        msg['To'] = EMAIL_RECIPIENT
        msg['Subject'] = "Accident Alert Detected!"

        maps_link = f"https://www.google.com/maps?q={LATITUDE},{LONGITUDE}"
        body = f"A potential accident has been detected.\n\nLocation: {maps_link}"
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
    global last_alert_time, video_writer, recording_end_time

    # Load the YOLO model
    model = YOLO(MODEL_PATH)
    class_names = model.names

    # Open the video source
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        print(f"Error: Could not open video source '{VIDEO_SOURCE}'")
        return

    # Create a directory to save incident snapshots
    if not os.path.exists('incidents'):
        os.makedirs('incidents')

    while True:
        success, frame = cap.read()
        if not success:
            print("End of video or cannot read frame.")
            break

        # Run YOLO detection once per frame for efficiency
        # The results object contains both the detections and the annotated frame.
        results = model(frame, verbose=False)

        # Check for accident conditions
        accident_detected = check_for_accident(results, class_names)

        # Get the annotated frame from the results for display
        annotated_frame = results[0].plot() # Get the annotated frame from the results

        # --- Alerting Logic ---
        current_time = time.time()
        if accident_detected and (current_time - last_alert_time > ALERT_COOLDOWN_SECONDS):
            last_alert_time = current_time
            print(f"--- ACCIDENT DETECTED! Triggering alerts and recording. ---")

            # Save a snapshot of the frame
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            image_filename = f"incidents/incident_{timestamp}.jpg"
            cv2.imwrite(image_filename, annotated_frame) # Save the frame with detections
            print(f"Saved incident snapshot to {image_filename}")

            # Send alerts
            send_email_alert(image_filename)
            send_sms_alert()

            # Start video recording if enabled
            if RECORD_VIDEO_ON_ALERT and video_writer is None:
                recording_end_time = current_time + RECORDING_SECONDS
                video_filename = f"incidents/incident_video_{timestamp}.avi"
                h, w, _ = annotated_frame.shape
                fourcc = cv2.VideoWriter_fourcc(*'XVID')
                video_writer = cv2.VideoWriter(video_filename, fourcc, 20.0, (w, h))
                print(f"Started recording incident video to {video_filename}")

        # --- Video Recording Logic ---
        if video_writer is not None:
            video_writer.write(annotated_frame)
            if current_time >= recording_end_time:
                video_writer.release()
                video_writer = None
                print("Finished recording incident video.")

        # --- Display Video ---
        # Display accident status on the frame
        if accident_detected:
            cv2.putText(annotated_frame, "ACCIDENT DETECTED", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3, cv2.LINE_AA)
        elif video_writer is not None:
             # Indicate that recording is in progress
            cv2.putText(annotated_frame, "RECORDING", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 165, 255), 3, cv2.LINE_AA)

        cv2.imshow("Accident Detection System", annotated_frame)

        # Exit loop if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release resources
    cap.release()
    if video_writer is not None:
        video_writer.release() # Ensure writer is released on exit
    cv2.destroyAllWindows()
    print("System shut down.")


if __name__ == "__main__":
    main()
