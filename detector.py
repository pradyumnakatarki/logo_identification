# train_model.py
import os
from ultralytics import YOLO

# ==========================================
# Config
# ==========================================
WORK_DIR = './tv_os_project'
YAML_PATH = os.path.join(WORK_DIR, 'data.yaml')
EPOCHS = 50

# ==========================================
# Training
# ==========================================
print("\nStarting the training run for the Manager Model...")

# Load the base model
model = YOLO('yolov8n.pt')

if not os.path.exists(YAML_PATH):
    print(f"Error: Couldn't find {YAML_PATH}. Did you run the dataset generator?")
    exit()

# Start training
results = model.train(
    data=YAML_PATH,
    epochs=EPOCHS,
    imgsz=640,
    rect=True,
    batch=128,
    workers=16,
    project=os.path.join(WORK_DIR, 'runs'),
    name='tv_logo_manager_model' # This is the stage 1 manager
)

print(f"Done! Best Manager Model saved at: {os.path.join(WORK_DIR, 'runs', 'tv_logo_manager_model', 'weights', 'best.pt')}")