"""Conservative color evidence for the classic world, without new labels.

Samples along the destination's isometric row, excluding detected sprites.
Unknown colors remain unknown: an empty detection list does not mean grass.
"""
import cv2
import numpy as np


class TerrainInspector:
    def __init__(self, frame, observation, perception):
        self.shape = frame.shape[:2]
        self.scale = np.array((frame.shape[1], frame.shape[0]), dtype=float)
        self.right = np.asarray(perception.right_vector)*self.scale
        self.radius = max(2, int(np.linalg.norm(self.right)*0.09))
        self.hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        self.excluded = np.zeros(self.shape, dtype=bool)
        for detection in observation.detections:
            x1,y1,x2,y2 = np.asarray(detection["bbox"], dtype=int)
            self.excluded[max(0,y1):min(self.shape[0],y2+1),max(0,x1):min(self.shape[1],x2+1)] = True

    def classify(self, point):
        center = np.asarray(point)*self.scale
        samples = []
        contributing = 0
        h,w = self.shape
        for offset in (-1.3,-0.85,-0.4,0,0.4,0.85,1.3):
            x,y = np.rint(center+offset*self.right).astype(int)
            # Ignore score/pause HUD and the edge of the viewport.
            if not self.radius <= x < w-self.radius or not max(self.radius,h*0.22) <= y < h-self.radius:
                continue
            patch = self.hsv[y-self.radius:y+self.radius+1,x-self.radius:x+self.radius+1]
            valid = ~self.excluded[y-self.radius:y+self.radius+1,x-self.radius:x+self.radius+1]
            if np.count_nonzero(valid) < valid.size*0.35:
                continue
            samples.append(patch[valid])
            contributing += 1
        if contributing < 2:
            return {"kind":"unknown", "confidence":0.0, "samples":contributing}
        pixels = np.concatenate(samples)
        hue,saturation,value = pixels.T
        water = (hue>=85)&(hue<=110)&(saturation>=85)&(value>=145)
        grass = (hue>=28)&(hue<=55)&(saturation>=70)&(value>=110)
        road = (saturation<=85)&(value>=45)&(value<=155)
        scores = {"water":float(water.mean()), "grass":float(grass.mean()), "road":float(road.mean())}
        kind = max(scores,key=scores.get)
        threshold = 0.60 if kind == "road" else 0.55
        return {"kind":kind if scores[kind]>=threshold else "unknown",
                "confidence":round(scores[kind],3), "samples":contributing}
