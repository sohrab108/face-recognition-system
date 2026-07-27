# cap.py  –  threaded camera reader (RTSP or webcam)
from threading import Thread
from queue import Queue
import cv2
import time


# ── Configure your sources here ────────────────────────────────────────────────
# Use integer 0/1/... for webcam, or an RTSP URL string for IP cameras.
SOURCES = [
    0,                                                                    # webcam
    # "rtsp://admin:1234567a@192.168.0.120:554/Streaming/Channels/102",  # IP cam 1
    # "rtsp://admin:1234567a@192.168.0.121:554/Streaming/Channels/102",  # IP cam 2
]
# ───────────────────────────────────────────────────────────────────────────────


class CameraReader(Thread):
    """
    Reads frames from a camera source in a background thread.
    Keeps only the latest frame in a Queue(maxsize=2) to avoid lag.
    """

    RECONNECT_DELAY = 2  # seconds between reconnect attempts

    def __init__(self, source, queue: Queue):
        super().__init__(daemon=True)
        self.source = source
        self.queue  = queue
        self._connect()

    def _connect(self):
        self.cap = cv2.VideoCapture(self.source)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        status = "OK" if self.cap.isOpened() else "FAILED"
        print(f"[CameraReader] source={self.source!r}  status={status}")

    def run(self):
        while True:
            ret, frame = self.cap.read()
            if not ret:
                print(f"[CameraReader] read failed, reconnecting: {self.source!r}")
                self.cap.release()
                time.sleep(self.RECONNECT_DELAY)
                self._connect()
                continue

            # drop old frame if queue is full (always show latest)
            if self.queue.full():
                try:
                    self.queue.get_nowait()
                except Exception:
                    pass
            self.queue.put(frame)


# ── Start threads and expose queues ────────────────────────────────────────────
queues: list[Queue] = []

for src in SOURCES:
    q = Queue(maxsize=2)
    CameraReader(src, q).start()
    queues.append(q)
