import cv2
import mediapipe as mp
import time


class poseDetector():
    def __init__(self, mode=False, modelComplexity=1, smooth=True, 
                 enableSegmentation=False, smoothSegmentation=True,
                 detectionCon=0.5, trackCon=0.5):
        self.mode = mode
        self.modelComplexity = modelComplexity
        self.smooth = smooth
        self.enableSegmentation = enableSegmentation
        self.smoothSegmentation = smoothSegmentation
        self.detectionCon = detectionCon
        self.trackCon = trackCon

        self.mpDraw = mp.solutions.drawing_utils
        self.mpPose = mp.solutions.pose
        self.pose = self.mpPose.Pose(
            static_image_mode=self.mode,
            model_complexity=self.modelComplexity,
            smooth_landmarks=self.smooth,
            enable_segmentation=self.enableSegmentation,
            smooth_segmentation=self.smoothSegmentation,
            min_detection_confidence=self.detectionCon,
            min_tracking_confidence=self.trackCon
        )
                
    def findPose(self, img, draw = True):

        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.pose.process(imgRGB)

        if self.results.pose_landmarks :
            
            if draw :
                self.mpDraw.draw_landmarks(img, self.results.pose_landmarks, self.mpPose.POSE_CONNECTIONS)
                return img
    def findPosition(self, img, draw= True):
        lmList = []
        if self.results.pose_landmarks :
            
            for id, lm in enumerate(self.results.pose_landmarks.landmark):
                h, w, c = img.shape
                # print(id, lm)
                cx, cy = int(lm.x*w), int(lm.y*h)
                lmList.append([id,cx,cy])
                if draw:
                    cv2.circle(img, (cx,cy), 10, (255,0,255), cv2.FILLED)

                return lmList


def main():
    cap = cv2.VideoCapture('videos/vid5.mp4')
    pTime =0
    detector = poseDetector()


    # Créer une fenêtre redimensionnable
    cv2.namedWindow('img', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('img', 800, 600)  # Ajustez selon vos besoins

    while True:
        success, img = cap.read()
        img = detector.findPose(img)
        lmList = detector.findPosition(img)
        print(lmList)

        cTime = time.time()
        fps = 1/(cTime-pTime)
        pTime = cTime

        cv2.putText(img, str(int(fps)),(70,50), cv2.FONT_HERSHEY_COMPLEX,3,(255,0,0),3)
        cv2.imshow('img', img)
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break


if __name__=="__main__":
    main()