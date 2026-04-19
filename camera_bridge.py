import cv2
import numpy as np

BLOOM_THRESHOLD = 0.60  # current normal baseline is ~0.53 in this demo setup
CAMERA_CANDIDATE_INDICES = (1, 0, 2, 3)

def get_camera_classification(camera_index=0):
    indices = CAMERA_CANDIDATE_INDICES if camera_index is None else (camera_index,)
    for idx in indices:
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            continue
        ret, frame = cap.read()
        cap.release()
        if not ret:
            continue
        h, w = frame.shape[:2]
        roi = frame[h//3:2*h//3, w//3:2*w//3]
        mean_b = float(np.mean(roi[:,:,0]))
        mean_g = float(np.mean(roi[:,:,1]))
        mean_r = float(np.mean(roi[:,:,2]))
        red_ratio = mean_r / (mean_b + mean_g + 1e-6)
        if red_ratio > BLOOM_THRESHOLD:
            return "ACTIVE BLOOM", red_ratio, frame
        return "NORMAL", red_ratio, frame
    return "OFFLINE", 0.0, None

if __name__ == "__main__":
    print("Calibration mode. Observe red_ratio values.")
    print("Clear water baseline first, then add red food coloring,")
    print("then add brown coloring. Set BLOOM_THRESHOLD between values.")
    import time
    for i in range(20):
        state, ratio, _ = get_camera_classification(camera_index=None)
        print(f"[{i+1}/20] State: {state} | Red ratio: {ratio:.4f}")
        time.sleep(2)
