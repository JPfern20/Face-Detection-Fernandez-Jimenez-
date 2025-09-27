import cv2
from managers import WindowManager, CaptureManager
from filters import canny_edge, contour_detection, circle_detection, face_detect, smile_detect, recognize_face

#Supplemnentary Part 1
class Cameo(object):
    def __init__(self):
        self._windowManager = WindowManager('Cameo', self.onkeypress)
        self._captureManager = CaptureManager(
            cv2.VideoCapture(0), self._windowManager, True)
        self._filter = None

    def run(self):
        """Run the main loop."""
        self._windowManager.createWindow()
        while self._windowManager.isWindowCreated:
            self._captureManager.enterFrame()
            frame = self._captureManager.frame
            if frame is not None:
                if self._filter == 'canny':
                    frame = canny_edge(frame)
                elif self._filter == 'face':
                    frame = face_detect(frame)
                elif self._filter == 'smile':
                    frame = smile_detect(frame)
                elif self._filter == 'contour':
                    frame = contour_detection(frame)
                elif self._filter == 'circle':
                    frame = circle_detection(frame)
                elif self._filter == 'recognize':
                    frame = recognize_face(frame)

                self._windowManager.show(frame)
                self._captureManager._frame = frame      
            self._captureManager.exitFrame()
            self._windowManager.processEvents()

    def onkeypress(self, keycode):
        """Handle a keypress.
        press 1 for canny edge
        press 2 for contour detection
        press 3 for circle detection
        press 0 for no filter
        press f for face detection
        press g for smile detection
        s -> Take a screenshot.
        v -> Start/stop recording screencast.
        escape -> Quit.
        """
        if keycode == 49:
            self._filter = 'canny'
        elif keycode == 114:
            self._filter = 'recognize'
        elif keycode == 102:
            self._filter = 'face'
        elif keycode == 103:
            self._filter = 'smile'
        elif keycode == 51:
            self._filter = 'circle'
        elif keycode == 50:
            self._filter = 'contour'
        elif keycode == 48:
            self._filter = None        
        elif keycode == 115:  # space
            self._captureManager.writeImage('screenshot.png')
        elif keycode == 118:  # tab
            if not self._captureManager.isWritingVideo:
                self._captureManager.startWritingVideo('screencast.avi')
            else:
                self._captureManager.stopWritingVideo()
        elif keycode == 27:  # escape
            self._windowManager.destroyWindow()

if __name__ == "__main__":
    print("""\npress 1 for canny edge
        press 2 for contour detection
        press 3 for circle detection
        press f for face detection
        press g for smile detection
        press 0 for no filter
        s -> Take a screenshot.
        v -> Start/stop recording screencast.
        escape -> Quit.""")
    

    Cameo().run()
    