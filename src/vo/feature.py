# src/vo/feature.py
import cv2


def create_orb_detector(n_features: int = 2000):
    return cv2.ORB_create(nfeatures=n_features)


def detect_and_describe(detector, image):
    keypoints, descriptors = detector.detectAndCompute(image, None)
    return keypoints, descriptors


def match_descriptors(desc1, desc2, ratio=0.75):
    """
    Brute-force Hamming matching + Lowe's ratio test for ORB descriptors.
    """
    if desc1 is None or desc2 is None:
        return []

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    knn_matches = bf.knnMatch(desc1, desc2, k=2)
    good = []
    for m, n in knn_matches:
        if m.distance < ratio * n.distance:
            good.append(m)
    return good
