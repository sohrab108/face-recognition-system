# Recognition.py  –  face embedding models
import cv2
import numpy as np
import onnxruntime as ort
import torch
from facenet_pytorch import InceptionResnetV1
import torchvision.transforms as transforms
from PIL import Image
from config import PATHS

arcface_path= PATHS["arcface"]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class Facereconizer:
    """
    Supported model_type values:
        "arcface"       – cv2.FaceRecognizerSF  (512-d, requires ArcFace .onnx)
        "arcface_onnx"  – direct ONNX inference  (512-d, same model)
        "facenet"       – InceptionResnetV1 pretrained on vggface2  (512-d)
    """

    ARCFACE_DEFAULT =arcface_path

    def __init__(
        self,
        model_type: str = "arcface",
        model_path: str = None,
        config: str = "",
        backend_id: int = 0,
        target_id: int = 0,
    ):
        self.model_type = model_type.lower()
        path = model_path or self.ARCFACE_DEFAULT

        if self.model_type == "arcface":
            self.recognizer = cv2.FaceRecognizerSF.create(
                model=path,
                config=config,
                backend_id=backend_id,
                target_id=target_id,
            )

        elif self.model_type == "arcface_onnx":
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            self._session    = ort.InferenceSession(path, providers=providers)
            self._in_name    = self._session.get_inputs()[0].name
            self._out_name   = self._session.get_outputs()[0].name

        elif self.model_type == "facenet":
            self.recognizer = InceptionResnetV1(pretrained="vggface2").eval().to(DEVICE)
            self._transform = transforms.Compose([
                transforms.Resize((160, 160)),
                transforms.ToTensor(),
                transforms.Normalize([0.5] * 3, [0.5] * 3),
            ])

        else:
            raise ValueError(f"Unsupported model_type: {model_type}")

        print(f"[Facereconizer] loaded model_type={model_type}  device={DEVICE}")

    # ------------------------------------------------------------------
    def embedder(self, face_img: np.ndarray) -> np.ndarray:
        """
        face_img : aligned BGR numpy array (112×112 for arcface, any size for facenet)
        Returns  : float32 1-D numpy embedding vector
        """
        if self.model_type == "arcface":
            return self._embed_arcface(face_img)
        elif self.model_type == "arcface_onnx":
            return self._embed_arcface_onnx(face_img)
        elif self.model_type == "facenet":
            return self._embed_facenet(face_img)

    # ------------------------------------------------------------------
    def _embed_arcface(self, face_img: np.ndarray) -> np.ndarray:
        emb = self.recognizer.feature(face_img)
        return emb.astype("float32").flatten()

    def _embed_arcface_onnx(self, face_img: np.ndarray) -> np.ndarray:
        face = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
        face = cv2.resize(face, (112, 112)).astype(np.float32)
        face = (face - 127.5) / 128.0
        face = np.transpose(face, (2, 0, 1))[np.newaxis, ...]
        emb  = self._session.run([self._out_name], {self._in_name: face})[0]
        return emb.flatten().astype("float32")

    def _embed_facenet(self, face_img: np.ndarray) -> np.ndarray:
        rgb    = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
        tensor = self._transform(Image.fromarray(rgb)).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            emb = self.recognizer(tensor)
        return emb.cpu().numpy().flatten().astype("float32")
