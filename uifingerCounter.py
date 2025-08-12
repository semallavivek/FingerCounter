import cv2
import time
import os
import numpy as np
import handTrackingModule as htm

wCam, hCam = 640, 480
cap = cv2.VideoCapture(0)
cap.set(3, wCam)
cap.set(4, hCam)

folderPath = "photos"
myList = os.listdir(folderPath)
print(myList)
overlayList = []
for imPath in myList:
    image = cv2.imread(f'{folderPath}/{imPath}')
    image = cv2.resize(image, (200, 200))  # Ensure same size
    overlayList.append(image)

print(len(overlayList))
pTime = 0
detector = htm.handDetector(detectionCon=0.75)
tipIds = [4, 8, 12, 16, 20]

while True:
    success, img = cap.read()
    if not success:
        break

    img = detector.findHands(img)
    lmList = detector.findPosition(img, draw=False)

    totalFingers = 0
    if len(lmList) != 0:
        fingers = []

        # Thumb
        fingers.append(1 if lmList[tipIds[0]][1] > lmList[tipIds[0] - 1][1] else 0)

        # Other fingers
        for id in range(1, 5):
            fingers.append(1 if lmList[tipIds[id]][2] < lmList[tipIds[id] - 2][2] else 0)

        totalFingers = fingers.count(1)

        # Overlay image (finger representation)
        img[10:210, 10:210] = overlayList[totalFingers-1] if totalFingers > 0 else overlayList[0]

        # Create semi-transparent rounded rectangle for finger count
        overlay = img.copy()
        cv2.rectangle(overlay, (20, 225), (220, 425), (0, 255, 0), -1)
        alpha = 0.4
        img = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)

        # Finger count text with shadow
        cv2.putText(img, str(totalFingers), (60, 370), cv2.FONT_HERSHEY_COMPLEX, 5, (0, 0, 0), 20)
        cv2.putText(img, str(totalFingers), (60, 370), cv2.FONT_HERSHEY_COMPLEX, 5, (255, 255, 255), 10)

    # FPS display in top-right with stylish look
    cTime = time.time()
    fps = 1/(cTime - pTime)
    pTime = cTime

    cv2.putText(img, f'FPS: {int(fps)}', (460, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3)

    cv2.imshow("Finger Counter", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
