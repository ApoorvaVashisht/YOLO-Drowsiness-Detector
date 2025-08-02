"""import matplotlib
matplotlib.use('TkAgg')  # Set GUI backend early"""
import torch
from matplotlib import pyplot as plt
import numpy as np
import cv2
import time
import uuid  # unique identifier
import os

model = torch.hub.load('ultralytics/yolov5', 'yolov5s')
img = 'carTraffic.png'
results = model(img)
results.print()

plt.imshow(np.squeeze(results.render()))
plt.axis('off')
plt.savefig("yolo_result.png", bbox_inches="tight")
plt.show(block=True)


# Real Time Detections
cap = cv2.VideoCapture(0)
time.sleep(1.0)
while cap.isOpened():
    ret, frame = cap.read()

    #Make detection
    real_time_res = model(frame)
    cv2.imshow('YOLO', np.squeeze(real_time_res.render()))

    if cv2.waitKey(10) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()

time.sleep(5)

IMAGES_PATH = os.path.join('data', 'images') #/data/images
os.makedirs(IMAGES_PATH, exist_ok=True)
labels = ['awake', 'drowsy']
number_imgs = 20
cap = cv2.VideoCapture(0)
time.sleep(1.0)
for label in labels:
    print('Collecting images for {}'.format(label))
    time.sleep(5)
    for img_num in range(number_imgs):
        print('Collecting images for {}, image number {}'.format(label,img_num))
        ret, frame = cap.read()
        imgname = os.path.join(IMAGES_PATH, label+'.'+str(uuid.uuid1())+'.jpg')
        success = cv2.imwrite(imgname, frame)
        if success:
            print(f"Saved {imgname}")
        else:
            print(f"Failed to save {imgname}")

        print(imgname)
        cv2.imshow('Image Collection', frame)
        time.sleep(2)
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break
cap.release()
cv2.destroyAllWindows()




