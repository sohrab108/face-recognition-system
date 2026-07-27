import cv2
from insightface.app import FaceAnalysis


class AgeGenderDetector:
    def __init__(self, use_gpu=True):
        """
        use_gpu=True  -> GPU
        use_gpu=False -> CPU
        """
        ctx_id = 0 if use_gpu else -1
        self.app = FaceAnalysis(name='buffalo_l')
        self.app.prepare(ctx_id=ctx_id)

    def detect_from_image(self, image_path):
        img = cv2.imread(image_path)
        return self._process(img)

    def detect_from_frame(self, frame):
        return self._process(frame)

    def _process(self, img):
        if img is None:
            raise ValueError("Image not loaded")
        age = None
        gender = None
        faces= self.app.get(img)
  
        if faces:
            for face in faces:
                age = face.age
                gender = "Male" if face.gender == 1 else "Female"

  
        return age,gender
