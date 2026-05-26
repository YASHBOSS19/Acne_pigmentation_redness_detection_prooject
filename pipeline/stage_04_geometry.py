import os
import cv2
import numpy as np
import mediapipe as mp

from pipeline.stage_01_loader import ImageLoader
from pipeline.stage_02_face_detect import FaceDetector
from pipeline.stage_03_segmentation import FaceSegmenter


class RegionExtractor:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self._get_face_mesh()

    @staticmethod
    def _get_face_mesh():
        """Cache the Mediapipe face mesh instance to avoid reloading graphs."""
        if not hasattr(RegionExtractor, "_cached_face_mesh"):
            RegionExtractor._cached_face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
            )
        return RegionExtractor._cached_face_mesh

    def get_landmarks(self, image):
        """Returns the 468 landmarks for the face."""
        results = self.face_mesh.process(image)
        if not results.multi_face_landmarks:
            return None
        return results.multi_face_landmarks[0]

    def extract_regions(self, image, skin_mask):
        """
        Splits the face into 4 NON-OVERLAPPING regions.
        """
        landmarks = self.get_landmarks(image)
        if not landmarks:
            print("No landmarks detected in crop.")
            return None

        h, w = image.shape[:2]
        regions = {}

        # --- PRECISE REGION MAPPING ---
        indices = {
            # FOREHEAD
            "forehead": [
                10, 338, 297, 332, 284, 251,
                301, 298, 333, 299, 337, 151, 336, 9, 107, 66, 105, 63,
                71, 21, 54, 103, 67, 109, 10,
            ],
            # LEFT CHEEK
            "left_cheek": [
                329, 348, 347, 346, 340, 372, 264,
                356, 454, 323, 361, 288, 397, 365, 379,
                394, 430, 422, 287, 410, 322, 391, 423, 371, 329,
            ],
            # RIGHT CHEEK
            "right_cheek": [
                47, 126, 209, 203,
                206, 216, 212, 210, 169, 150,
                136, 172, 58, 132, 93, 234,
                227, 111, 117, 118, 119, 120, 121, 47,
            ],
            # CHIN
            "chin": [
                152, 377, 400, 378, 379,
                394, 430, 422, 273,
                335, 406, 313, 18, 83, 182, 106, 43,
                202, 210, 169, 150,
                149, 176, 148, 152,
            ],
        }

        for name, points in indices.items():
            # 1. Create a blank mask
            poly_mask = np.zeros((h, w), dtype=np.uint8)

            # 2. Get (x,y) coordinates
            poly_points = []
            for idx in points:
                if idx < len(landmarks.landmark):
                    pt = landmarks.landmark[idx]
                    px, py = int(pt.x * w), int(pt.y * h)
                    poly_points.append([px, py])

            if not poly_points:
                continue

            poly_points = np.array(poly_points, np.int32)

            # Use Convex Hull to wrap the points tightly
            hull = cv2.convexHull(poly_points)
            cv2.fillPoly(poly_mask, [hull], 255)

            # 3. Intersection
            final_mask = cv2.bitwise_and(poly_mask, skin_mask)

            # 4. Extract
            x, y, w_r, h_r = cv2.boundingRect(final_mask)

            if w_r < 5 or h_r < 5:
                continue

            region_crop = cv2.bitwise_and(image, image, mask=final_mask)
            region_crop = region_crop[y : y + h_r, x : x + w_r]
            region_mask = final_mask[y : y + h_r, x : x + w_r]

            contour, _ = cv2.findContours(final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            largest_contour = None
            if contour:
                largest_contour = max(contour, key=cv2.contourArea)

            regions[name] = {
                "image": region_crop,
                "mask": region_mask,
                "bbox": (x, y, w_r, h_r),
                "contour": largest_contour,
            }

        return regions


class RegionExtractionPipeline:
    """Convenience runner to reach Stage 4 directly from a raw image path."""

    def __init__(self, output_root="data/processed", target_width=1024, loader=None, detector=None, segmenter=None, extractor=None):
        self.output_root = output_root
        self.loader = loader or ImageLoader(target_width=target_width)
        self.detector = detector or FaceDetector()
        self.segmenter = segmenter or FaceSegmenter()
        self.extractor = extractor or RegionExtractor()
        self.regions = ["forehead", "left_cheek", "right_cheek", "chin"]

        for region in self.regions:
            os.makedirs(os.path.join(self.output_root, region), exist_ok=True)

    def process_path(self, image_path, save_outputs=True):
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        image = self.loader.load_from_path(image_path)
        return self._run(image, base_name, save_outputs)

    def process_image(self, image, name="image", save_outputs=True):
        return self._run(image, name, save_outputs)

    def _run(self, image, base_name, save_outputs):
        if image is None:
            return {}

        cropped_face, _ = self.detector.detect_and_crop(image)
        if cropped_face is None:
            return {}

        _, skin_mask = self.segmenter.segment_face(cropped_face)
        if skin_mask is None:
            return {}

        regions = self.extractor.extract_regions(cropped_face, skin_mask)
        if not regions:
            return {}

        if save_outputs:
            for region_name, region_data in regions.items():
                save_img = cv2.cvtColor(region_data["image"], cv2.COLOR_RGB2BGR)
                save_path = os.path.join(self.output_root, region_name, f"{base_name}_{region_name}.jpg")
                cv2.imwrite(save_path, save_img)

        return regions


if __name__ == "__main__":
    # Load the original crop and the mask we made in Step 3
    img_path = "debug_step2_crop.jpg"
    mask_path = "debug_step3_mask.jpg"

    image = cv2.imread(img_path)
    # Important: Mask must be single channel (grayscale)
    skin_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    if image is not None and skin_mask is not None:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        extractor = RegionExtractor()
        regions = extractor.extract_regions(image_rgb, skin_mask)

        if regions:
            print(f"Extracted {len(regions)} regions!")
            for name, region_data in regions.items():
                # Save each region to check
                save_name = f"debug_step4_{name}.jpg"
                cv2.imwrite(save_name, cv2.cvtColor(region_data["image"], cv2.COLOR_RGB2BGR))
                print(f"Saved {save_name}")
        else:
            print("Extraction failed.")
    else:
        print("Missing input files. Run Step 2 and 3 first.")
