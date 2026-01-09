import os
import cv2
import face_recognition
import numpy as np
from flask import Flask, render_template, request, redirect, url_for

app = Flask(__name__, template_folder='templates', static_folder='static')
app.config['UPLOAD_FOLDER'] = 'uploads'

# Ensure the upload folder exists
if not os.path.exists(app.config['UPLOAD_FOLDER']):
    os.makedirs(app.config['UPLOAD_FOLDER'])

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'reference_image' not in request.files or 'drone_video' not in request.files:
            return redirect(request.url)

        reference_image_file = request.files['reference_image']
        drone_video_file = request.files['drone_video']

        if reference_image_file.filename == '' or drone_video_file.filename == '':
            return redirect(request.url)

        ref_img_path = os.path.join(app.config['UPLOAD_FOLDER'], reference_image_file.filename)
        video_path = os.path.join(app.config['UPLOAD_FOLDER'], drone_video_file.filename)

        reference_image_file.save(ref_img_path)
        drone_video_file.save(video_path)

        result = process_video(ref_img_path, video_path)

        return render_template('index.html', result=result)

    return render_template('index.html', result=None)

from multiprocessing import Process, Queue

def face_processing_worker(frame, reference_encoding, frame_number, result_queue):
    """This function runs in a separate process to isolate the unstable library calls."""
    try:
        # Convert the image from BGR color (which OpenCV uses) to RGB color (which face_recognition uses)
        rgb_frame = frame[:, :, ::-1]

        face_locations = face_recognition.face_locations(rgb_frame)
        face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

        for face_encoding in face_encodings:
            distances = face_recognition.face_distance([reference_encoding], face_encoding)
            distance = distances[0]

            if distance < 0.6:
                confidence = (1 - distance) * 100
                result_queue.put(f"Match found! Confidence: {confidence:.2f}% at frame {frame_number}.")
                return
    except Exception as e:
        # This will catch Python-level errors, like the 'incompatible arguments' one
        print(f"Caught exception in worker for frame {frame_number}: {e}")
        pass # Silently ignore frames that cause Python-level errors

    # If no match is found or an error occurs, put a sentinel value
    result_queue.put(None)

def process_video(ref_img_path, video_path):
    print("--- Starting Video Processing ---")
    try:
        print(f"Loading reference image from: {ref_img_path}")
        reference_image = face_recognition.load_image_file(ref_img_path)
        reference_encoding = face_recognition.face_encodings(reference_image)[0]
        print("Reference image loaded and encoded successfully.")
    except Exception as e:
        print(f"An error occurred loading the reference image: {e}")
        return f"An error occurred loading the reference image: {e}"

    print(f"Opening video file: {video_path}")
    video_capture = cv2.VideoCapture(video_path)
    if not video_capture.isOpened():
        return "Error: Could not open video file."
        
    frame_number = 0
    print("Starting to process video frames...")

    result_queue = Queue()

    while video_capture.isOpened():
        ret, frame = video_capture.read()
        if not ret:
            print("End of video reached.")
            break

        frame_number += 1
        
        if frame_number % 5 != 0:
            continue

        print(f"Processing frame number {frame_number}...")
        
        # Create and start a worker process for the current frame
        worker = Process(target=face_processing_worker, args=(frame, reference_encoding, frame_number, result_queue))
        worker.start()
        
        # Wait for the worker to finish or timeout (e.g., 10 seconds)
        worker.join(timeout=10)

        # If the worker is still alive after the timeout, it's likely stuck or crashed
        if worker.is_alive():
            print(f"Worker for frame {frame_number} timed out or crashed. Terminating and skipping.")
            worker.terminate()
            worker.join()
            continue

        # Check if the worker found a match
        result = result_queue.get()
        if result:
            print(f"Match found by worker: {result}")
            video_capture.release()
            # Ensure all other workers are terminated before returning
            worker.terminate()
            return result

    video_capture.release()
    print("No match found after processing the entire video.")
    print("--- Video Processing Finished ---")
    return "No match found in the video."

if __name__ == '__main__':
    app.run(debug=True)
