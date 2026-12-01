# Accident Detection System

## Project Overview
An AI-based Accident Detection System that uses YOLOv8 and OpenCV to detect people and vehicles in video streams and identify potential accident situations based on their proximity.

The system captures incident snapshots, records video clips and supports emergency notifications through email and Twilio.

## Features
- Real-time video processing using OpenCV
- Object detection using YOLOv8
- Detection of people, cars, trucks and buses
- Person-vehicle proximity detection
- Automatic incident image capture
- Incident video recording
- Email alerts with image attachments
- Emergency voice calls using Twilio
- Flask-based application interface

## Technologies Used
- Python
- OpenCV
- YOLOv8
- Ultralytics
- Flask
- Twilio
- SMTP

## Project Structure
mini-project/
|-- incidents/
|-- uploads/
|-- templates/
|   |-- index.html
|-- app.py
|-- accident_detection_system.py
|-- test_video_detector.py
|-- requirements.txt
|-- yolov8n.pt
|-- test_video.mp4
|-- README.md

## Installation

1. Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd YOUR_REPOSITORY_NAME
```

2. Create a virtual environment:

```bash
python -m venv venv
```

3. Activate it on Windows:

```powershell
venv\Scripts\activate
```

4. Install dependencies:

```bash
pip install -r requirements.txt
```

## Environment Configuration

Configure the following environment variables before running the application.

**Email configuration:**
- EMAIL_SENDER
- EMAIL_PASSWORD
- EMAIL_RECIPIENT

**Twilio configuration:**
- TWILIO_ACCOUNT_SID
- TWILIO_AUTH_TOKEN
- TWILIO_PHONE_NUMBER
- EMERGENCY_PHONE_NUMBER

Never publish actual passwords, authentication tokens or private credentials.

## Run the Application

```bash
python app.py
```

## Important Note
This is an academic prototype. Accident detection is based on object detection and proximity thresholds; it should not be treated as a certified accident detection or emergency response system.