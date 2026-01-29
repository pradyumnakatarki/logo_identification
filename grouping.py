import os
import json
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import cosine_distances
from tqdm import tqdm
import numpy as np
import shutil

# ================= CONFIGURATION =================
LOGO_DIR = './data/logos'
OUTPUT_FILE = './tv_os_project/confusion_groups.json'
DEBUG_DIR = './tv_os_project/debug_groups'  # Folders to inspect the result visually

# 0.0 to 1.0. Lower = stricter.
# 0.1 means "Group items that are extremely similar (almost duplicates)"
# 0.3 means "Group items that share the same general structure/color"
# Start with 0.15 for logos.
SIMILARITY_THRESHOLD = 0.15 
# =================================================

# 1. Setup the "Eye" (Feature Extractor)
print("👁️ Loading Vision Model (ResNet18)...")
# Use a standard pre-trained ResNet
weights = models.ResNet18_Weights.IMAGENET1K_V1
model = models.resnet18(weights=weights)
# Remove the final classification layer (we want features, not predictions)
model = nn.Sequential(*list(model.children())[:-1]) 
model.eval()

# Image Preprocessing (Standard ImageNet normalization)
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def get_embedding(img_path):
    try:
        input_image = Image.open(img_path).convert("RGB")
        input_tensor = preprocess(input_image)
        input_batch = input_tensor.unsqueeze(0)  # Create mini-batch
        
        with torch.no_grad():
            output = model(input_batch)
        
        # Flatten to a 1D vector (512 dimensions)
        return output.squeeze().numpy()
    except Exception as e:
        print(f"Error reading {img_path}: {e}")
        return None

# ================= EXECUTION =================
print("🧠 Extracting Visual DNA from logos...")
logo_files = sorted([f for f in os.listdir(LOGO_DIR) if f.lower().endswith('.png')])
embeddings = []
valid_files = []

for f in tqdm(logo_files):
    path = os.path.join(LOGO_DIR, f)
    emb = get_embedding(path)
    if emb is not None:
        embeddings.append(emb)
        valid_files.append(f)

# Convert to matrix
X = np.array(embeddings)
print(f"   Matrix Shape: {X.shape}")

# 2. Compute Distances (Cosine Distance is best for visual similarity)
# 0.0 = Identical, 1.0 = Completely opposite
print("📐 Calculating Similarity Distances...")
distance_matrix = cosine_distances(X)

# 3. Clustering (DBSCAN)
# We use DBSCAN because we don't need to tell it "how many" groups to find.
# It finds them naturally based on density.
print("🔗 Grouping Clusters...")
clusterer = DBSCAN(eps=SIMILARITY_THRESHOLD, min_samples=2, metric='precomputed')
labels = clusterer.fit_predict(distance_matrix)

# 4. Process Results
groups = {}  # key: label_id, value: list of filenames
ungrouped = []

for idx, label in enumerate(labels):
    name = os.path.splitext(valid_files[idx])[0]
    
    if label == -1:
        # -1 means "Noise" (No neighbors found within threshold) -> Ungrouped
        ungrouped.append(name)
    else:
        if label not in groups:
            groups[label] = []
        groups[label].append(name)

# Format for JSON
final_groups = list(groups.values())

# 5. Save JSON
with open(OUTPUT_FILE, 'w') as f:
    json.dump(final_groups, f, indent=4)

print(f"\n✅ VISUAL CLUSTERING COMPLETE")
print(f"   Found {len(final_groups)} Groups based on visual similarity.")
print(f"   Found {len(ungrouped)} Unique logos.")

# 6. (Optional) Create Visual Debug Folders
# This lets you actually SEE if the groups make sense
if os.path.exists(DEBUG_DIR): shutil.rmtree(DEBUG_DIR)
os.makedirs(DEBUG_DIR)

print(f"\n📸 Generaing Visual Debug at {DEBUG_DIR} (Check this!)...")
# Save top 20 groups just for check
for i, group in enumerate(final_groups[:20]):
    group_dir = os.path.join(DEBUG_DIR, f"group_{i}")
    os.makedirs(group_dir)
    for name in group:
        # Copy file
        src = os.path.join(LOGO_DIR, name + ".png")
        dst = os.path.join(group_dir, name + ".png")
        shutil.copy(src, dst)
        
print("   Done. Go open that folder and check if the grouping is 'vibe' accurate.")