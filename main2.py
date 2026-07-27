import cv2
import matplotlib.pyplot as plt
import torch
  

import Align
import Recognition
import Detect
import Normalization
import database
from Similarity import Similarity
import pic_cheker
from cap import queues

root_path=r"c:\sohrab\AI\AI_requirements\data\employee"
# _=database.build_face_database(root_path=root_path)


DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print("Device:", DEVICE) 




detect=Detect.FaceDetector()
Recegnizer=Recognition.Facereconizer()  



aligner=Align.FaceAligner(recognizer_model=Recegnizer)
L2Normalizer=Normalization.L2Normalizer()
searcher = Similarity()





thickness=2
i=1
name ="Unknown"
color=(0,255,0)
# pipeline = (
#     'rtspsrc location="rtsp://root:SGEadmin@169.254.99.132/axis-media/media.amp?streamprofile=fast" '
#     'latency=0 ! rtph264depay ! h264parse ! omxh264dec ! '
#     'videoconvert ! appsink'
# )
# cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

tm=cv2.TickMeter()
# cap=cv2.VideoCapture("rtsp://root:SGEadmin@192.168.0.90/axis-media/media.amp?streamprofile=fast",cv2.CAP_FFMPEG)
rtsp_lsit=["rtsp://admin:1234567a@192.168.0.120:554/Streaming/Channels/102","rtsp://admin:1234567a@192.168.0.121:554/Streaming/Channels/102"]
# cap=cv2.VideoCapture(0)
for idx, q in enumerate(queues):
    if not q.empty():
        frame = q.get()

while True:
    
    if not cap.isOpened():
        print("Error: Cannot access the webcam")
        exit()


    ret,image = cap.read()
    if not ret:
        print("Error: Cannot read a frame from the webcam")
        break
    
    # image=cv2.rotate(image,cv2.ROTATE_180) 
    
    


    tm.start()
    vozooh,num_vozooh=pic_cheker.varaince_for_lablacian(image)
    if vozooh:
        detected_face_img,face=detect.detect(frame=image)
        if  detected_face_img:
            
            
        
            for face_data in detected_face_img:
                bbox = face_data['bbox']
                landmark= face_data['landmarks']
                score=face_data['score']
            
                aligned_pic=aligner.align(frame=image,bbox=bbox,landmarks=landmark,score=score)
            
                if aligned_pic is None:
            
                    print("❌ align failed | bbox:", bbox, "| landmarks:", landmark)
                    continue   # این face را رد کن

                embedd_vector = Recegnizer.embedder(aligned_pic)

                if embedd_vector is None:
                    continue
                normal_embedd_vector=L2Normalizer.normalize(embedd_vector)
                name, confidence = searcher.search(normal_embedd_vector,threshold=0.7)
        
            
                if detected_face_img:

                    cv2.putText(image, f"{name} DC:({confidence:.2f})", (int(bbox[0]), int(bbox[1]-10)),cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    cv2.rectangle(image,(bbox[0],bbox[1]),(bbox[0]+bbox[2], bbox[1]+bbox[3]), color, thickness)
                                
                
                                
                                
                    cv2.circle(image,(landmark[4],landmark[5]), 2,(255, 0, 0),thickness)
                    cv2.circle(image,(landmark[6],landmark[7]), 2, (0, 0, 255),thickness)
                    cv2.circle(image,(landmark[8],landmark[9]), 2, (0, 255, 0),thickness)
                    cv2.circle(image,(landmark[0],landmark[1]), 2, (255, 0, 255),thickness)
                    cv2.circle(image,(landmark[2],landmark[3]), 2, (0, 255, 255),thickness)
        else:
            print("face is not in pic")
    tm.stop() 
    # print(tm.getFPS())
    
    
    cv2.imshow("Webcam", image)   
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break    

         

cap.release()
cv2.destroyAllWindows()
   





   
    
