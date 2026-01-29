import os
from ultralytics import YOLO

# ================= CONFIGURATION =================
WORK_DIR = './tv_os_project'
# Must match where generate_classifier_data.py saves the images
DATASET_DIR = os.path.join(WORK_DIR, 'classifier_dataset')

# Renamed from 'tv_logo_specialist' to 'tv_logo_identifier'
RUN_NAME = 'tv_logo_identifier' 

EPOCHS = 20
IMG_SIZE = 128
BATCH_SIZE = 64
# =================================================

def train_identifier():
    # 1. Sanity Check
    train_dir = os.path.join(DATASET_DIR, 'train')
    if not os.path.exists(train_dir):
        print(f"Error: Dataset not found at {train_dir}")
        print("Please run 'generate_classifier_data.py' before training.")
        return

    # Count classes automatically
    classes = [d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))]
    print("Starting identifier training...")
    print(f"Targeting {len(classes)} logo classes.")
    print(f"Input dimensions: {IMG_SIZE}x{IMG_SIZE}.")

    # 2. Load Model (Nano Classification)
    model = YOLO('yolov8n-cls.pt')

    # 3. Train
    print("\nTraining started...")
    results = model.train(
        data=DATASET_DIR,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        project=os.path.join(WORK_DIR, 'runs'),
        name=RUN_NAME,
        exist_ok=True,
        degrees=10,          # +/- 10 degrees rotation
        fliplr=0.0,          # Disable horizontal flip (logos must maintain orientation)
    )

    # 4. Validate
    print("\nValidating model...")
    metrics = model.val()
    print(f"Top-1 Accuracy: {metrics.top1:.4f}")
    
    print("\nProcess complete.")
    print(f"Best weights saved to: {os.path.join(WORK_DIR, 'runs', RUN_NAME, 'weights', 'best.pt')}")

if __name__ == '__main__':
    train_identifier()