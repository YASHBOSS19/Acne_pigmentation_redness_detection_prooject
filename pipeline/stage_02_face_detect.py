import cv2
import mediapipe as mp
import numpy as np


class FaceDetector:
    def __init__(self, confidence=0.7):
        self.mp_face_detection = mp.solutions.face_detection # type: ignore
        self.detector = self.mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=confidence)
        # model_selection=1 is for 'full range' (faces slightly further away), 0 is for close-up (selfies).
        # We use 1 to be safe, but for a pure selfie app, 0 is slightly faster.

    def detect_and_crop(self, image, padding=0.2):
        """
        Detects face, adds padding, and crops.
        Args:
            image: RGB numpy array
            padding: Percentage of face size to add as border (0.2 = 20%)
        Returns:
            cropped_face: The cropped image (RGB)
            bbox: The bounding box coordinates (x, y, w, h) used for cropping
        """
        if image is None:
            return None, None

        h, w, _ = image.shape
        results = self.detector.process(image)

        if not results.detections:
            print("No face detected.")
            return None, None

        # Assume the largest face is the user
        best_detection = max(
            results.detections,
            key=lambda d: d.location_data.relative_bounding_box.width * d.location_data.relative_bounding_box.height,
        )

        bbox = best_detection.location_data.relative_bounding_box

        # Convert relative (0-1) coords to pixels
        x = int(bbox.xmin * w)
        y = int(bbox.ymin * h)
        bw = int(bbox.width * w)
        bh = int(bbox.height * h)

        # Add Padding (so we don't cut off the chin/forehead)
        pad_x = int(bw * padding)
        pad_y = int(bh * padding)

        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w, x + bw + pad_x)
        y2 = min(h, y + bh + pad_y)

        cropped_face = image[y1:y2, x1:x2]

        # Check if crop is valid
        if cropped_face.size == 0:
            return None, None

        return cropped_face, (x1, y1, x2 - x1, y2 - y1)


if __name__ == "__main__":
    img_path = "data/raw/test_selfie.jpg"

    raw_img = cv2.imread(img_path)
    if raw_img is not None:
        rgb_img = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)

        detector = FaceDetector()
        face, box = detector.detect_and_crop(rgb_img)

        if face is not None:
            print(f"Face detected! Box: {box}")
            # Save to verify (convert back to BGR)
            cv2.imwrite("debug_step2_crop.jpg", cv2.cvtColor(face, cv2.COLOR_RGB2BGR))
            print("Saved debug_step2_crop.jpg")
        else:
            print("Could not detect face.")
    else:
        print(f"Could not load image at {img_path}. (Make sure you have a test image!)")
