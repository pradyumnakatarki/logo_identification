import os
import cv2
import json
import logging
import numpy as np
from typing import Dict, Set, Tuple, List, Optional
from ultralytics import YOLO

# ================= CONFIGURATION =================
PROJECT_ROOT = './tv_os_project'
CONFUSION_MAP_PATH = os.path.join(PROJECT_ROOT, 'confusion_groups.json')

# Model Artifacts
DETECTOR_WEIGHTS = os.path.join(PROJECT_ROOT, 'runs/tv_logo_manager_model/weights/best.pt')
CLASSIFIER_WEIGHTS = os.path.join(PROJECT_ROOT, 'runs/tv_logo_identifier/weights/best.pt')

# I/O Settings
INPUT_SOURCE_DIR = './data/test_images'
OUTPUT_RESULT_DIR = os.path.join(PROJECT_ROOT, 'inference_results')

# Inference Parameters
DETECTION_CONF_THRESHOLD = 0.4
ROI_PADDING_PIXELS = 5
# =================================================

# Configure Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_ambiguity_mapping(json_path: str) -> Set[str]:
    """
    Parses the confusion groups JSON to identify which detection labels 
    require secondary classification.

    Args:
        json_path (str): Path to the confusion_groups.json file.

    Returns:
        Set[str]: A set of label names (e.g., 'Group_001_Sony') that trigger
                  the secondary classifier.
    """
    if not os.path.exists(json_path):
        logger.warning(f"Ambiguity mapping file not found at {json_path}. Pipeline will run in detection-only mode.")
        return set()

    try:
        with open(json_path, 'r') as f:
            groups = json.load(f)
        
        # Reconstruct the synthetic group labels generated during training
        # Format must match 'detector_dataset_generator.py': "Group_{index:03d}_{first_item}"
        ambiguous_labels = set()
        for i, group in enumerate(groups):
            if group:  # Ensure group is not empty
                label = f"Group_{i:03d}_{group[0]}"
                ambiguous_labels.add(label)
        
        logger.info(f"Loaded {len(ambiguous_labels)} ambiguous class groups for refinement.")
        return ambiguous_labels
    except Exception as e:
        logger.error(f"Failed to parse ambiguity mapping: {e}")
        return set()

def extract_roi(frame: np.ndarray, bbox: np.ndarray, padding: int = 0) -> np.ndarray:
    """
    Extracts a Region of Interest (ROI) from the frame with optional padding.
    """
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    
    # Apply padding with boundary checks
    cx1 = max(0, x1 - padding)
    cy1 = max(0, y1 - padding)
    cx2 = min(w, x2 + padding)
    cy2 = min(h, y2 + padding)
    
    return frame[cy1:cy2, cx1:cx2]

def run_pipeline():
    """
    Executes the hierarchical inference pipeline on the input directory.
    """
    # 1. Directory Setup
    os.makedirs(OUTPUT_RESULT_DIR, exist_ok=True)
    if not os.path.exists(INPUT_SOURCE_DIR):
        logger.error(f"Input directory {INPUT_SOURCE_DIR} does not exist.")
        return

    # 2. Model Initialization
    logger.info("Initializing Primary Detector (Stage 1)...")
    if not os.path.exists(DETECTOR_WEIGHTS):
        logger.critical(f"Detector weights missing: {DETECTOR_WEIGHTS}")
        return
    detector = YOLO(DETECTOR_WEIGHTS)

    logger.info("Initializing Fine-Grained Classifier (Stage 2)...")
    classifier = None
    if os.path.exists(CLASSIFIER_WEIGHTS):
        classifier = YOLO(CLASSIFIER_WEIGHTS)
    else:
        logger.warning("Classifier weights missing. Pipeline will skip Class Refinement stage.")

    # 3. Load Logic
    trigger_groups = load_ambiguity_mapping(CONFUSION_MAP_PATH)

    # 4. Processing Loop
    image_files = [f for f in os.listdir(INPUT_SOURCE_DIR) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    logger.info(f"Starting inference on {len(image_files)} images...")

    for img_file in image_files:
        img_path = os.path.join(INPUT_SOURCE_DIR, img_file)
        frame = cv2.imread(img_path)
        
        if frame is None:
            logger.warning(f"Could not read image: {img_path}")
            continue

        # --- Stage 1: Object Detection ---
        results = detector.predict(frame, conf=DETECTION_CONF_THRESHOLD, verbose=False)
        detections = results[0]

        for box in detections.boxes:
            # Extract detection metadata
            class_id = int(box.cls[0])
            conf_score = float(box.conf[0])
            initial_label = detector.names[class_id]
            coords = box.xyxy[0].cpu().numpy().astype(int)
            
            x1, y1, x2, y2 = coords
            
            final_label = initial_label
            final_conf = conf_score
            render_color = (0, 255, 0) # Green (Stage 1 Confidence)

            # --- Stage 2: Class Refinement (Conditional) ---
            if initial_label in trigger_groups and classifier is not None:
                roi = extract_roi(frame, coords, padding=ROI_PADDING_PIXELS)
                
                if roi.size > 0:
                    # Run classification on the extracted crop
                    cls_results = classifier.predict(roi, verbose=False)
                    
                    # Extract top-1 prediction
                    top1_idx = cls_results[0].probs.top1
                    top1_name = cls_results[0].names[top1_idx]
                    top1_conf = float(cls_results[0].probs.top1conf)
                    
                    # Update label with refined class
                    final_label = top1_name
                    final_conf = top1_conf
                    render_color = (0, 165, 255) # Orange (Stage 2 Refinement)
            
            # --- Visualization ---
            # Bounding Box
            cv2.rectangle(frame, (x1, y1), (x2, y2), render_color, 2)
            
            # Label & Confidence
            label_text = f"{final_label} {final_conf:.2f}"
            (w_text, h_text), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            
            # Text background for readability
            cv2.rectangle(frame, (x1, y1 - 20), (x1 + w_text, y1), render_color, -1)
            cv2.putText(frame, label_text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Export Result
        save_path = os.path.join(OUTPUT_RESULT_DIR, f"result_{img_file}")
        cv2.imwrite(save_path, frame)
        logger.info(f"Processed {img_file} -> {save_path}")

    logger.info("Pipeline execution completed successfully.")

if __name__ == "__main__":
    run_pipeline()