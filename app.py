import cv2
import os
import time
import smtplib
import threading
import json

from flask import Flask, render_template, Response, request, redirect, url_for
from ultralytics import YOLO

from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.image import MIMEImage

from twilio.rest import Client


# ============================================================
# CONFIG
# ============================================================

MODEL_PATH = "yolov8n.pt"

ALERT_COOLDOWN_SECONDS = 60
SENSOR_ALERT_COOLDOWN = 60

ACCIDENT_CONFIRM_FRAMES = 8   # important

LATITUDE = 22.9734
LONGITUDE = 78.6569

EMAIL_SENDER = os.environ.get("EMAIL_SENDER")
EMAIL_PASSWORD = os.environ.get("EMAIL_PASSWORD")
EMAIL_RECIPIENT = os.environ.get("EMAIL_RECIPIENT")

TWILIO_ACCOUNT_SID = os.environ.get("TWILIO_ACCOUNT_SID")
TWILIO_AUTH_TOKEN = os.environ.get("TWILIO_AUTH_TOKEN")
TWILIO_PHONE_NUMBER = os.environ.get("TWILIO_PHONE_NUMBER")
EMERGENCY_PHONE_NUMBER = os.environ.get("EMERGENCY_PHONE_NUMBER")


# ============================================================
# FLASK
# ============================================================

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
INCIDENT_FOLDER = "incidents"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(INCIDENT_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


# ============================================================
# GLOBALS
# ============================================================

last_alert_time = 0
last_sensor_alert_time = 0

accident_frame_count = 0

model = YOLO(MODEL_PATH)
class_names = model.names


# ============================================================
# EMAIL
# ============================================================

def send_alert_email(message, lat, lon, image_path=None):

    try:
        msg = MIMEMultipart()

        msg["From"] = EMAIL_SENDER
        msg["To"] = EMAIL_RECIPIENT
        msg["Subject"] = "Accident Alert"

        maps_link = f"https://maps.google.com/?q={lat},{lon}"

        body = f"""
{message}

Location:
{maps_link}

Please check immediately.
"""

        msg.attach(MIMEText(body, "plain"))

        if image_path and os.path.exists(image_path):
            with open(image_path, "rb") as f:
                img = MIMEImage(f.read())
                msg.attach(img)

        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(EMAIL_SENDER, EMAIL_PASSWORD)
        server.sendmail(EMAIL_SENDER, EMAIL_RECIPIENT, msg.as_string())
        server.quit()

        print("Email sent")

    except Exception as e:
        print("Email failed:", e)


# ============================================================
# TWILIO CALL
# ============================================================

def make_emergency_call():

    if not all([
        TWILIO_ACCOUNT_SID,
        TWILIO_AUTH_TOKEN,
        TWILIO_PHONE_NUMBER,
        EMERGENCY_PHONE_NUMBER
    ]):
        print("Twilio config missing")
        return

    try:
        client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)

        call = client.calls.create(
            twiml="""
<Response>
<Say voice="alice">
Emergency alert. Accident detected.
Please respond immediately.
</Say>
</Response>
""",
            to=EMERGENCY_PHONE_NUMBER,
            from_=TWILIO_PHONE_NUMBER
        )

        print("Call initiated:", call.sid)

    except Exception as e:
        print("Call failed:", e)


def trigger_emergency_call():
    threading.Thread(target=make_emergency_call, daemon=True).start()


# ============================================================
# INCIDENT LOG
# ============================================================

def log_incident(source, lat, lon):

    record = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": source,
        "latitude": lat,
        "longitude": lon
    }

    try:
        with open("incidents.json", "r") as f:
            data = json.load(f)
    except:
        data = []

    data.append(record)

    with open("incidents.json", "w") as f:
        json.dump(data, f, indent=4)


# ============================================================
# COLLISION DETECTION (IoU)
# ============================================================

def calculate_iou(boxA, boxB):

    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interW = max(0, xB - xA)
    interH = max(0, yB - yA)

    interArea = interW * interH

    if interArea == 0:
        return 0

    boxAArea = (boxA[2]-boxA[0]) * (boxA[3]-boxA[1])
    boxBArea = (boxB[2]-boxB[0]) * (boxB[3]-boxB[1])

    return interArea / float(boxAArea + boxBArea - interArea)


def check_for_collision(detections):

    # include all common road objects
    valid_classes = [
        "person",
        "car",
        "truck",
        "bus",
        "motorcycle",
        "bicycle"
    ]

    boxes = []

    for r in detections:
        for box in r.boxes:

            cls_id = int(box.cls[0])
            class_name = class_names[cls_id]
            conf = float(box.conf[0])

            # filter useful objects + confidence
            if class_name in valid_classes and conf > 0.5:

                x1, y1, x2, y2 = box.xyxy[0]

                boxes.append([x1, y1, x2, y2, class_name])

    # check collision between ANY two objects
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):

            boxA = boxes[i]
            boxB = boxes[j]

            # 🚫 ignore person-person overlap (very common, not accident)
            if boxA[4] == "person" and boxB[4] == "person":
                continue

            iou = calculate_iou(boxA, boxB)

            if iou > 0.2:   # collision threshold

                print(f"Collision detected: {boxA[4]} with {boxB[4]}")
                return True

    return False


# ============================================================
# VIDEO PROCESSING
# ============================================================

def process_video(source):

    global last_alert_time, accident_frame_count

    cap = cv2.VideoCapture(source)

    while True:

        success, frame = cap.read()
        if not success:
            break

        results = model(frame, verbose=False)
        annotated = results[0].plot()

        collision = check_for_collision(results)

        if collision:
            accident_frame_count += 1
        else:
            accident_frame_count = 0

        current_time = time.time()

        if (accident_frame_count > ACCIDENT_CONFIRM_FRAMES and
            current_time - last_alert_time > ALERT_COOLDOWN_SECONDS):

            last_alert_time = current_time
            accident_frame_count = 0

            print("🚨 COLLISION DETECTED")

            filename = f"incidents/incident_{int(time.time())}.jpg"
            cv2.imwrite(filename, annotated)

            send_alert_email(
                "Collision detected from video",
                LATITUDE,
                LONGITUDE,
                filename
            )

            trigger_emergency_call()
            log_incident("video", LATITUDE, LONGITUDE)

        _, buffer = cv2.imencode(".jpg", annotated)

        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" +
               buffer.tobytes() + b"\r\n")

    cap.release()


# ============================================================
# SENSOR API
# ============================================================

@app.route("/sensor_alert", methods=["POST"])
def sensor_alert():

    global last_sensor_alert_time

    now = time.time()

    if now - last_sensor_alert_time < SENSOR_ALERT_COOLDOWN:
        return {"status": "cooldown"}

    last_sensor_alert_time = now

    data = request.json

    acc = data.get("acceleration")
    lat = data.get("latitude")
    lon = data.get("longitude")

    print("Mobile accident detected:", acc)

    send_alert_email("Mobile sensor accident detected", lat, lon)
    trigger_emergency_call()
    log_incident("mobile", lat, lon)

    return {"status": "ok"}


# ============================================================
# ROUTES
# ============================================================

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():

    source = request.args.get("source")

    if source == "0":
        video_source = 0
    else:
        video_source = os.path.join(UPLOAD_FOLDER, source)

    return Response(
        process_video(video_source),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/start_stream", methods=["POST"])
def start_stream():

    file = request.files["video_file"]

    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    return redirect(url_for("video_feed", source=file.filename))


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True,
        ssl_context="adhoc"
    )

