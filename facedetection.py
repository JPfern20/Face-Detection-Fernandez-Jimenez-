import cv2
import os
import numpy as np
from managers import WindowManager, CaptureManager

# Disable MSMF backend to avoid Windows-specific issues (fallback to others)
os.environ["OPENCV_VIDEOIO_PRIORITY_MSMF"] = "0"

# Face Saver Function (with DirectShow backend for reliability)
def face_saver():
    """
    A function that captures video from the webcam, detects faces using Haar cascades,
    and on key press 's', crops the largest detected face, resizes it to 200x200 square,
    converts to grayscale, and saves as .pgm in a 'faces' folder.
    
    Controls (in this mode):
    - 's': Save the current detected face as grayscale .pgm (200x200) in 'faces/' folder.
           Files are named sequentially: face_001.pgm, face_002.pgm, etc.
    - 'q' or Escape: Quit and return to main app.
    
    Note: Ensure different facial expressions when pressing 's' to capture variety.
    Images are forced to square 200x200 (resized, may distort if aspect ratio differs).
    """
    # Create 'faces' folder if it doesn't exist
    folder = 'faces'
    if not os.path.exists(folder):
        os.makedirs(folder)
    
    # Initialize video capture with DirectShow backend (more reliable on Windows)
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("Error: Could not open webcam. Check if it's in use or try troubleshooting steps.")
        return
    
    # Load Haar cascade for face detection
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    # Counter for saved images
    save_count = 0
    
    print("Face saver started. Press 's' to save detected face as 200x200 grayscale .pgm.")
    print("Press 'q' or Escape to quit and return to Cameo.")
    print("Make different facial expressions before pressing 's'.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to capture frame in face saver.")
            break
        
        # Convert to grayscale for detection (but keep original for display)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        
        # Draw rectangles around detected faces (for visualization)
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
        
        # Display the frame
        cv2.imshow('Face Saver - Press s to save, q/Esc to quit', frame)
        
        # Handle key press
        key = cv2.waitKey(1) & 0xFF
        if key == ord('s') or key == ord('S'):
            if len(faces) > 0:
                # Get the largest face (by area)
                largest_face = max(faces, key=lambda rect: rect[2] * rect[3])
                x, y, w, h = largest_face
                
                # Crop the face region from grayscale
                face_crop = gray[y:y+h, x:x+w]
                
                if face_crop.size > 0:
                    # Resize to 200x200 square (forces square, may distort aspect ratio)
                    face_resized = cv2.resize(face_crop, (200, 200))
                    
                    # Save as .pgm (grayscale PGM format)
                    filename = os.path.join(folder, f'face_{save_count+1:03d}.pgm')
                    success = cv2.imwrite(filename, face_resized)
                    if success:
                        save_count += 1
                        print(f"Saved: {filename}")
                    else:
                        print(f"Error: Failed to save {filename}.")
                else:
                    print("Warning: Empty face crop detected.")
            else:
                print("No face detected. Please ensure a face is visible.")
        
        elif key == ord('q') or key == 27:  # 'q' or Escape
            break
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print(f"Face saver ended. Saved {save_count} images to '{folder}/' folder.")

# Simplified Cameo Class (with capture pause/resume for face_saver)
class Cameo(object):
    def __init__(self):
        self._windowManager = WindowManager('Cameo', self.onkeypress)
        self._captureManager = CaptureManager(
            cv2.VideoCapture(0, cv2.CAP_DSHOW), self._windowManager, True)  # Use DirectShow

    def run(self):
        """Run the main loop (plain video feed, no filters)."""
        self._windowManager.createWindow()
        while self._windowManager.isWindowCreated:
            self._captureManager.enterFrame()
            frame = self._captureManager.frame
            if frame is not None:
                # No filter application - show raw frame
                self._windowManager.show(frame)
                self._captureManager._frame = frame      
            self._captureManager.exitFrame()
            self._windowManager.processEvents()

    def onkeypress(self, keycode):
        """Handle a keypress.
        press p for face saver (captures faces as .pgm images)
        s -> Take a screenshot.
        v -> Start/stop recording screencast.
        escape -> Quit.
        """
        if keycode == 112:  # 'p' for face saver
            print("Pausing main capture and launching face saver...")
            # Pause main capture: Release the underlying VideoCapture
            if hasattr(self._captureManager, '_capture') and self._captureManager._capture:
                self._captureManager._capture.release()
                self._captureManager._capture = None
                print("Main capture paused.")
            else:
                print("Warning: Could not pause main capture (check CaptureManager implementation).")
            
            # Run face saver (it uses its own capture)
            face_saver()
            
            # Resume main capture: Recreate CaptureManager with fresh VideoCapture
            print("Resuming main capture...")
            self._captureManager = CaptureManager(
                cv2.VideoCapture(0, cv2.CAP_DSHOW), self._windowManager, True)
            print("Main capture resumed.")
        
        elif keycode == 115:  # space (s for screenshot)
            self._captureManager.writeImage('screenshot.png')
        elif keycode == 118:  # tab (v for video)
            if not self._captureManager.isWritingVideo:
                self._captureManager.startWritingVideo('screencast.avi')
            else:
                self._captureManager.stopWritingVideo()
        elif keycode == 27:  # escape
            self._windowManager.destroyWindow()

if __name__ == "__main__":
    print("""\npress p for face saver (captures faces as 200x200 grayscale .pgm images)
        s -> Take a screenshot.
        v -> Start/stop recording screencast.
        escape -> Quit.""")
    
    Cameo().run()
