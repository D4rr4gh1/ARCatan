import threading
import time

class LatestFrame:
  """Reads the camera on a background thread and keeps only the newest frame.

  cap.read() returns queued frames in order, so when processing is slower than the
  camera the queue grows and the picture falls further behind real time (and key
  presses with it). Draining the camera continuously removes that lag."""

  def __init__(self, capture):
    self.capture = capture
    self.lock = threading.Lock()
    self.frame, self.ok, self.running = None, True, True
    threading.Thread(target=self._drain, daemon=True).start()

  def _drain(self):
    while self.running:
      ok, frame = self.capture.read()
      with self.lock:
        self.ok, self.frame = ok, frame
      if not ok:
        break

  def read(self):
    """Returns (ok, newest frame), waiting for the first frame; a frame is returned once."""
    while self.running:
      with self.lock:
        if not self.ok:
          return False, None
        if self.frame is not None:
          frame, self.frame = self.frame, None
          return True, frame
      time.sleep(0.001)
    return False, None

  def release(self):
    self.running = False
    self.capture.release()