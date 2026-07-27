# file detect.py
import cv2


class FaceDetector:
    """
    Original YuNet detector.
    bbox format: (x, y, w, h)  — consistent with all other classes.
    """
    def __init__(
        self,
        model_path=r"E:\models\face_detection_yunet_2023mar.onnx",
        model_type="yunet",
        input_size=(320, 320),
        score_threshold=0.8,
        nms_threshold=0.3,
        top_k=20
    ):
        self.detector = cv2.FaceDetectorYN.create(
            model=model_path,
            config="",
            input_size=input_size,
            score_threshold=score_threshold,
            nms_threshold=nms_threshold,
            top_k=top_k
        )

    def detect(self, frame):
        self.detector.setInputSize((frame.shape[1], frame.shape[0]))
        number_of_face, faces = self.detector.detect(frame)

        if faces is None or number_of_face == 0:
            return [], None

        results = []
        for face in faces:
            if len(face) != 15:
                raise ValueError("Unexpected YuNet output format")
            x, y, w, h = face[:4]
            # bbox as (x, y, w, h) — NOT (x, y, x2, y2)
            face_data = {
                "bbox": (int(x), int(y), int(w), int(h)),
                "score": float(face[-1]),
                "landmarks": list(map(int, face[4:-1]))
            }
            results.append(face_data)

        return results, faces

#     "_________________________________________________________________________________________"
import cv2
import numpy as np
import onnxruntime

class FaceDetector2:
    def __init__(
            self,
            model_type="yunet",
            model_path=None,
            conf_threshold =0.5,
            input_size =(640, 640)     
            ):
        self.model_type = model_type.lower()
        
        if self.model_type == "yunet":
            path = model_path or r"E:\models\face_detection_yunet_2023mar.onnx"
            self.detector = cv2.FaceDetectorYN.create( 
                model=path, config="", input_size=(320, 320),
                score_threshold=0.8, nms_threshold=0.3, top_k=20
            )
        
        elif self.model_type == "scrfd":
            path = model_path or r"C:\Users\Hi\Downloads\scrfd_2.5g_bnkps.onnx"
            
            # استفاده از ONNX Runtime برای لود کردن SCRFD
            self.session = onnxruntime.InferenceSession(path, providers=['CPUExecutionProvider'])
            self.input_name = self.session.get_inputs()[0].name
            self.input_shape = (640, 640) # سایز استاندارد SCRFD
    def _distance2bbox(self, points, distance):
        x1 = points[:, 0] - distance[:, 0]
        y1 = points[:, 1] - distance[:, 1]
        x2 = points[:, 0] + distance[:, 2]
        y2 = points[:, 1] + distance[:, 3]
        return np.stack([x1, y1, x2, y2], axis=-1)

    def _distance2kps(self, points, distance):
        preds = []
        for i in range(0, distance.shape[1], 2):
            px = points[:, 0] + distance[:, i]
            py = points[:, 1] + distance[:, i + 1]
            preds.append(px)
            preds.append(py)
        return np.stack(preds, axis=-1)

    def detect(self, frame):
        if self.model_type == "yunet":
            return self._detect_yunet(frame)
        elif self.model_type == "scrfd":
            return self._detect_scrfd(frame)

    def _detect_yunet(self, frame):
        self.detector.setInputSize((frame.shape[1], frame.shape[0]))
        number_of_face, faces = self.detector.detect(frame)
        
        if faces is None: return [], None
        
        results = []
        for face in faces:
            results.append({
                "bbox": tuple(map(int, face[:4])),
                "score": float(face[-1]),
                "landmarks": list(map(int, face[4:-1]))
            })
        return results, faces

  
    def _detect_scrfd(self, frame):
        h, w = frame.shape[:2]
        scale = self.input_size[0] / max(h, w)
        
        # پیش‌پردازش
        img_resized = cv2.resize(frame, (int(w * scale), int(h * scale)))
        img_input = np.zeros((self.input_size[1], self.input_size[0], 3), dtype=np.uint8)
        img_input[:img_resized.shape[0], :img_resized.shape[1]] = img_resized
        blob = cv2.dnn.blobFromImage(img_input, 1.0/128, self.input_size, (127.5, 127.5, 127.5), swapRB=True)

        # اجرای مدل
        net_outs = self.session.run(None, {self.session.get_inputs()[0].name: blob})
        
        all_bboxes, all_scores, all_kpss = [], [], []

        for i, stride in enumerate(self.strides):
            scores = net_outs[i].flatten()
            bboxes = net_outs[i + 3] * stride
            kpss = net_outs[i + 6] * stride
            
            # تولید Anchorها
            h_grid, w_grid = self.input_size[1] // stride, self.input_size[0] // stride
            anchor_centers = np.stack(np.mgrid[:h_grid, :w_grid][::-1], axis=-1).astype(np.float32)
            anchor_centers = (anchor_centers * stride).reshape((-1, 2))
            
            # مدیریت تعداد آنکورها (رفع خطایی که قبلاً داشتی)
            num_anchors = bboxes.shape[0] // anchor_centers.shape[0]
            if num_anchors > 1:
                anchor_centers = np.repeat(anchor_centers, num_anchors, axis=0)

            pos_inds = np.where(scores >= self.conf_threshold)[0]
            if len(pos_inds) > 0:
                all_bboxes.append(self._distance2bbox(anchor_centers, bboxes)[pos_inds] / scale)
                all_scores.append(scores[pos_inds])
                all_kpss.append(self._distance2kps(anchor_centers, kps)[pos_inds] / scale)

        if not all_scores: return [], None

        all_bboxes = np.vstack(all_bboxes)
        all_scores = np.concatenate(all_scores)
        all_kpss = np.vstack(all_kpss)

        # NMS
        indices = cv2.dnn.NMSBoxes(all_bboxes.tolist(), all_scores.tolist(), self.conf_threshold, self.nms_threshold)
        
        results = []
        raw_faces = [] # برای هماهنگی با فرمت خروجی yunet (اختیاری)
        
        for i in indices:
            idx = i[0] if isinstance(i, (list, np.ndarray)) else i
            bbox = all_bboxes[idx]
            # تبدیل به فرمت [x, y, w, h] برای هماهنگی با YuNet
            x1, y1, x2, y2 = bbox
            w_box, h_box = x2 - x1, y2 - y1
            
            res = {
                "bbox": (int(x1), int(y1), int(w_box), int(h_box)),
                "score": float(all_scores[idx]),
                "landmarks": list(map(int, all_kpss[idx]))
            }
            results.append(res)
            raw_faces.append(list(res["bbox"]) + res["landmarks"] + [res["score"]])

        return results, np.array(raw_faces)
# img=r"C:\sohrab\AI\AI_requirements\data\employee\sohrab\image_04_01_2026_579.jpg"
# detect=FaceDetector2(model_type="scrfd")
# detected_face_img,face=detect.detect(frame=img)
# print(detected_face_img)
import cv2
import numpy as np
import onnxruntime

class FaceDetector3:
    def __init__(self, model_type="yunet", model_path=None, conf_threshold=0.5, input_size=(640, 640)):
        self.model_type = model_type.lower()
        self.conf_threshold = conf_threshold
        self.input_size = input_size
        self.nms_threshold = 0.4 # مقدار استاندارد برای حذف باکس‌های تکراری
        
        if self.model_type == "yunet":
            path = model_path or r"E:\models\face_detection_yunet_2023mar.onnx"
            # YuNet به صورت داخلی سایز را مدیریت می‌کند اما مقدار اولیه لازم دارد
            self.detector = cv2.FaceDetectorYN.create( 
                model=path, config="", input_size=(320, 320),
                score_threshold=self.conf_threshold, nms_threshold=0.3, top_k=50
            )  
        
        elif self.model_type == "scrfd":
            path = model_path or r"C:\Users\Hi\Downloads\scrfd_2.5g_bnkps.onnx"
            self.session = onnxruntime.InferenceSession(path, providers=['CPUExecutionProvider'])
            self.input_name = self.session.get_inputs()[0].name
            self.strides = [8, 16, 32] # استرایدهای استاندارد FPN در SCRFD

    def _distance2bbox(self, points, distance):
        x1 = points[:, 0] - distance[:, 0]
        y1 = points[:, 1] - distance[:, 1]
        x2 = points[:, 0] + distance[:, 2]
        y2 = points[:, 1] + distance[:, 3]
        return np.stack([x1, y1, x2, y2], axis=-1)

    def _distance2kps(self, points, distance):
        preds = []
        for i in range(0, distance.shape[1], 2):
            px = points[:, 0] + distance[:, i]
            py = points[:, 1] + distance[:, i + 1]
            preds.append(px)
            preds.append(py)
        return np.stack(preds, axis=-1)

    def detect(self, frame):
        if self.model_type == "yunet":
            return self._detect_yunet(frame)
        elif self.model_type == "scrfd":
            return self._detect_scrfd(frame)

    def _detect_yunet(self, frame):
        self.detector.setInputSize((frame.shape[1], frame.shape[0]))
        number_of_face, faces = self.detector.detect(frame)
        if faces is None: return [], None
        
        results = []
        for face in faces:
            results.append({
                "bbox": tuple(map(int, face[:4])), # x, y, w, h
                "score": float(face[-1]),
                "landmarks": list(map(int, face[4:-1]))
            })
        return results, faces

    def _detect_scrfd(self, frame):
        h_orig, w_orig = frame.shape[:2]
        # محاسبه Scale برای بازگرداندن مختصات به تصویر اصلی
        scale = self.input_size[0] / max(h_orig, w_orig)
        
        # پیش‌پردازش (Resize و Padding برای حفظ نسبت ابعاد)
        img_resized = cv2.resize(frame, (int(w_orig * scale), int(h_orig * scale)))
        img_input = np.zeros((self.input_size[1], self.input_size[0], 3), dtype=np.uint8)
        img_input[:img_resized.shape[0], :img_resized.shape[1]] = img_resized
        
        # تبدیل به فرمت مورد نیاز ONNX (Blob)
        blob = cv2.dnn.blobFromImage(img_input, 1.0/128, self.input_size, (127.5, 127.5, 127.5), swapRB=True)

        # اجرای مدل
        net_outs = self.session.run(None, {self.input_name: blob})
        
        all_bboxes, all_scores, all_kpss = [], [], []

        for i, stride in enumerate(self.strides):
            scores = net_outs[i].flatten()
            bboxes = net_outs[i + 3] * stride
            kpss = net_outs[i + 6] * stride
            
            # تولید شبکه نقاط (Anchor Centers)
            h_grid, w_grid = self.input_size[1] // stride, self.input_size[0] // stride
            anchor_centers = np.stack(np.mgrid[:h_grid, :w_grid][::-1], axis=-1).astype(np.float32)
            anchor_centers = (anchor_centers * stride).reshape((-1, 2))
            
            # انطباق تعداد نقاط با تعداد خروجی‌ها (Broadcasting fix)
            num_anchors = bboxes.shape[0] // anchor_centers.shape[0]
            if num_anchors > 1:
                anchor_centers = np.repeat(anchor_centers, num_anchors, axis=0)

            pos_inds = np.where(scores >= self.conf_threshold)[0]
            if len(pos_inds) > 0:
                all_bboxes.append(self._distance2bbox(anchor_centers, bboxes)[pos_inds] / scale)
                all_scores.append(scores[pos_inds])
                all_kpss.append(self._distance2kps(anchor_centers, kpss)[pos_inds] / scale)

        if not all_scores: return [], None

        # تجمیع تمام نتایج لایه‌های مختلف
        all_bboxes = np.vstack(all_bboxes)
        all_scores = np.concatenate(all_scores)
        all_kpss = np.vstack(all_kpss)

        # NMS برای حذف باکس‌های هم‌پوشان
        indices = cv2.dnn.NMSBoxes(all_bboxes.tolist(), all_scores.tolist(), self.conf_threshold, self.nms_threshold)
        
        results = []
        raw_faces = [] 
        
        if len(indices) > 0:
            for i in indices.flatten():
                x1, y1, x2, y2 = all_bboxes[i]
                # تبدیل به فرمت x, y, w, h برای سازگاری با YuNet
                w_box, h_box = x2 - x1, y2 - y1
                
                res = {
                    "bbox": (int(x1), int(y1), int(w_box), int(h_box)),
                    "score": float(all_scores[i]),
                    "landmarks": list(map(int, all_kpss[i]))
                }
                results.append(res)
                # ساخت یک آرایه شبیه به خروجی خام OpenCV برای سازگاری بیشتر
                raw_faces.append(list(res["bbox"]) + res["landmarks"] + [res["score"]])

        return results, np.array(raw_faces)

# --- تست عملیاتی ---
if __name__ == "__main__":
    test_img = cv2.imread(r"C:\sohrab\AI\AI_requirements\data\employee\sohrab\image_04_01_2026_579.jpg")
    if test_img is not None:
        detector = FaceDetector2(model_type="scrfd")
        faces_data, raw_faces = detector.detect(test_img)
        print(f"تعداد چهره یافت شده: {len(faces_data)}")
        for face in faces_data:
            print(f"امتیاز: {face['score']:.2f} | باکس: {face['bbox']}")