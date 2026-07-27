# main.py
import cv2
from cap import queues
import time
import matplotlib.pyplot as plt
import torch
from facemask_detection.pre_trained_models import get_model



import Align
import Recognition
import Detect
import Normalization
import database
from Similarity import Similarity
import pic_cheker
from cap import queues
from age_gender import AgeGenderDetector
from tracker import DeepSort
from enum import Enum
import distanse
import b
import maskD

class DetectionModel(str, Enum):
    YUNET = "yunet"
    SCRFD = "scrfd"
    MTCNN = "mtcnn"

class AlignModel(str, Enum):
    ARCFACE = "arcface"



class RecognitionModel(str, Enum):
    ARCFACE = "arcface"
    FACENET = "facenet"
    ARCFACE_ONNX= "arcface_onnx"


def api(
    Detection_model: DetectionModel,
    align_model: AlignModel,
    Recognition_model: RecognitionModel,
    Age_gender_detector: bool = False,
    tracker_system:bool=True,
    micru_batch_proseccing:bool=False,
    mask_detection:bool=False

):
    ...

    root_path=r"c:\sohrab\AI\AI_requirements\data\employee"
    # _=database.build_face_database(root_path=root_path)


    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    print("Device:", DEVICE) 




    detect=Detect.FaceDetector3(Detection_model)
    Recegnizer=Recognition.Facereconizer(model_type=Recognition_model)  
    Recegnizer_arcface_onnx=Recognition.Facereconizer(model_type="arcface_onnx")  
    Recegnizer_align=Recognition.Facereconizer(model_type=align_model)  



    aligner=Align.FaceAligner(recognizer_model=Recegnizer_align)
    L2Normalizer=Normalization.L2Normalizer()
    searcher = Similarity()
    ageGenderDetector=AgeGenderDetector()
    trackers = [DeepSort(max_age=30) for _ in queues]
   
    embedding_worker=b.MicroBatchEmbeddingWorker(model=Recegnizer)




    frame_count = 0 
    detect_interval = 15 


    thickness=2
    i=1
    name ="Unknown"
    color=(0,255,0)
    tm=cv2.TickMeter()
    running = True



    while running:
        for idx, q in enumerate(queues):
            if q.empty():
                continue






             
             
            image=q.get()
            tracker = trackers[idx]
            
            vozooh,num_vozooh=pic_cheker.varaince_for_lablacian(image)
            if not vozooh:
                tm.reset()
                tm.start()
                if tracker_system:
                    run_detect = (frame_count % detect_interval == 0)
                else:
                    run_detect=True 
                detections=[]
                embeddings = []

                if run_detect:
                    
                    detected_face_img,face=detect.detect(frame=image)
                    if  detected_face_img:
                    
                    
                
                        aligned_faces = []
                        bboxes_temp = []
                        ages_temp = []
                        genders_temp = []
 
                        for face_data in detected_face_img:
                            bbox = face_data['bbox']
                            landmark= face_data['landmarks']
                            score=face_data['score']
                            aligned_pic=aligner.align(frame=image,bbox=bbox,landmarks=landmark,score=score)
                            if mask_detection:   
                                out=maskD.mask(aligned_pic)
                            if aligned_pic is None:
                
                                print("❌ align failed | bbox:", bbox, "| landmarks:", landmark)
                                continue   # این face را رد کن
                            
                            if Age_gender_detector :
                                age,gender=ageGenderDetector.detect_from_frame(image)
                            else:
                                age,gender=None,None
                            if micru_batch_proseccing:
                                aligned_faces.append(aligned_pic)
         
                        if micru_batch_proseccing:
                            for aligned_pic in aligned_faces:

                                result = embedding_worker.try_add_face(aligned_pic)
                            embeddings = embedding_worker.embed_batch(aligned_faces)
                        else:

                              

                     

                            embedd_vector= Recegnizer.embedder(aligned_pic)

                            if embedd_vector is None:
                                continue
                            normal_embedd_vector=L2Normalizer.normalize(embedd_vector)
                            detections.append(bbox)
                            embeddings.append(normal_embedd_vector)
                            tm.stop()

                else:
                    # هیچ detect جدیدی نیست، اما tracker ادامه می‌دهد
                    detections = []
                    embeddings = []
                if tracker_system:
                    tracks = tracker.update(detections, embeddings)
                    for t in tracks:
                        if t.time_since_update > 0:
                            continue
                        x, y, x2,y2 = map(int, t.bbox)
                        x2=x+x2
                        y2=y+y2
            
                        name, confidence = searcher.search(t.embedding, threshold=0.6)
                        color = (0,255,0) if name != "Unknown" else (0,0,255)
                        
                            
                        cv2.putText(image, f"{name} RS:({confidence:.2f}){age}{gender}", (int(t.bbox[0]), int(t.bbox[1]-10)),cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                        cv2.rectangle(image, (x,y), (x2, y2), color, thickness)
                else:
                    name, confidence = searcher.search(normal_embedd_vector, threshold=0.6)
                    color = (0,255,0) if name != "Unknown" else (0,0,255)
                        
                    cv2.putText(image, f"{name} RS:({confidence:.2f}){age}{gender}", (int(bbox[0]), int(bbox[1]-10)),cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    cv2.rectangle(image, (bbox[0], bbox[1]), (bbox[0]+bbox[2],bbox[1]+bbox[3]), color, thickness)


            
                        

                        
            
                    cv2.circle(image,(landmark[4],landmark[5]), 2,(255, 0, 0),thickness)
                    cv2.circle(image,(landmark[6],landmark[7]), 2, (0, 0, 255),thickness)
                    cv2.circle(image,(landmark[8],landmark[9]), 2, (0, 255, 0),thickness)
                    cv2.circle(image,(landmark[0],landmark[1]), 2, (255, 0, 255),thickness)
                    cv2.circle(image,(landmark[2],landmark[3]), 2, (0, 255, 255),thickness)
                    frame_count+=1
                    
            # else:
                    # print("face is not in pic")
            
        
            cv2.imshow(f"Cam {idx}",image)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                running = False
                break
    cv2.destroyAllWindows()
    
    print(tm.getFPS())
    return print("sucsess")
# api(Detection_model= "yunet",align_model="arcface",Recognition_model="facenet",tracker_system=True,Age_gender_detector=True)
       
api(Detection_model="yunet",
    align_model="arcface",
    Recognition_model="facenet",
    tracker_system=False ,
    Age_gender_detector=False,
    micru_batch_proseccing=False,
    mask_detection=False,
    )

