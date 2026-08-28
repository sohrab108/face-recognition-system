import cv2
import numpy as np
import onnxruntime as ort


class AgeGenderDetector:

    def __init__(self, use_gpu=True):

        model_path = (
            r"C:\Users\EMTOO\.insightface\models"
            r"\buffalo_l\genderage.onnx"
        )

        if use_gpu:
            providers = [
                "CUDAExecutionProvider",
                "CPUExecutionProvider"
            ]
        else:
            providers = [
                "CPUExecutionProvider"
            ]

        self.session = ort.InferenceSession(
            model_path,
            providers=providers
        )

        input_info = self.session.get_inputs()[0]
        output_info = self.session.get_outputs()[0]

        self.input_name = input_info.name
        self.output_name = output_info.name

        self.input_size = (
            input_info.shape[3],
            input_info.shape[2]
        )

        print("GenderAge input:", input_info.shape)
        print("GenderAge output:", output_info.shape)
        print("GenderAge providers:", self.session.get_providers())

    def predict(self, aligned_face):

        if aligned_face is None:
            raise ValueError("aligned_face is None")

        # -----------------------------------------
        # 1. Resize to model input: 96x96
        # -----------------------------------------

        face = cv2.resize(
            aligned_face,
            self.input_size,
            interpolation=cv2.INTER_LINEAR
        )

        # -----------------------------------------
        # 2. InsightFace preprocessing
        #
        # genderage:
        # input_mean = 0
        # input_std  = 1
        #
        # cv2.dnn.blobFromImage also performs:
        # HWC -> CHW
        # BGR -> RGB
        # batch dimension
        # -----------------------------------------

        blob = cv2.dnn.blobFromImage(
            face,
            scalefactor=1.0,
            size=self.input_size,
            mean=(0.0, 0.0, 0.0),
            swapRB=True,
            crop=False
        )

        # -----------------------------------------
        # 3. ONNX inference
        # -----------------------------------------

        pred = self.session.run(
            [self.output_name],
            {
                self.input_name: blob
            }
        )[0][0]

        # -----------------------------------------
        # 4. InsightFace decoding
        #
        # pred[0] -> Female score
        # pred[1] -> Male score
        # pred[2] -> age / 100
        # -----------------------------------------

        gender = int(np.argmax(pred[:2]))

        age = int(
            np.round(
                pred[2] * 100
            )
        )

        gender_name = (
            "Male"
            if gender == 1
            else "Female"
        )

        return age, gender_name

    def detect_from_frame(self, aligned_face):

        return self.predict(aligned_face)

    def detect_from_image(self, image_path):

        img = cv2.imread(image_path)

        if img is None:
            raise ValueError(
                f"Could not load image: {image_path}"
            )

        return self.predict(img)