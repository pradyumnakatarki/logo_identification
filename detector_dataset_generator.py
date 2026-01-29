# generate_dataset.py
import os
import shutil
import random
import yaml
import json
from PIL import Image
from tqdm import tqdm

# ==========================================
# Config - Paths
# ==========================================
SOURCE_ROOT = './data' 
BG_SOURCE_DIR = os.path.join(SOURCE_ROOT, 'backgrounds')
LOGO_SOURCE_DIR = os.path.join(SOURCE_ROOT, 'logos')

WORK_DIR = './tv_os_project'  
DATASET_DIR = os.path.join(WORK_DIR, 'final_dataset')
CONFUSION_JSON = os.path.join(WORK_DIR, 'confusion_groups.json')

# ==========================================
# Setup & Mapping
# ==========================================
print("Starting the pipeline in grouped mode...")

# Clear out the old dataset if it exists so we don't get duplicates
if os.path.exists(DATASET_DIR):
    print(f"Cleaning up old dataset at {DATASET_DIR}...")
    shutil.rmtree(DATASET_DIR)

# Grab the background images
bg_files = [f for f in os.listdir(BG_SOURCE_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
random.shuffle(bg_files)

# Grab the logos
logo_files = sorted([f for f in os.listdir(LOGO_SOURCE_DIR) if f.lower().endswith('.png')])

print(f"Found {len(bg_files)} backgrounds and {len(logo_files)} raw logos.")

def create_class_mapper(json_path, logo_files_list):
    """
    Figures out if a logo belongs to a 'confusion group' or stands alone.
    Returns a dict mapping: 'Specific_Logo_Name' -> 'Group_Name'
    """
    raw_names = [os.path.splitext(f)[0] for f in logo_files_list]
    
    mapper = {}
    
    # checking if we have the groups file
    if os.path.exists(json_path):
        print(f"Loading confusion groups from {json_path}")
        with open(json_path, 'r') as f:
            groups = json.load(f)
        
        # assign group names
        for i, group in enumerate(groups):
            # Naming the group after the first member so it's readable
            group_label = f"Group_{i:03d}_{group[0]}"
            for name in group:
                mapper[name] = group_label
    else:
        print("No confusion_groups.json found. Going with 1:1 mapping.")

    # Anything not in a group keeps its original name
    for name in raw_names:
        if name not in mapper:
            mapper[name] = name
            
    return mapper

# Build the map
class_mapper = create_class_mapper(CONFUSION_JSON, logo_files)

# Get the final list of class names (the groups + the singles)
final_class_names = sorted(list(set(class_mapper.values())))

print(f"Compacted {len(logo_files)} raw logos into {len(final_class_names)} detection classes.")

# ==========================================
# Image Generation
# ==========================================
dirs = {
    'train_img': os.path.join(DATASET_DIR, 'train/images'),
    'train_lbl': os.path.join(DATASET_DIR, 'train/labels'),
    'val_img': os.path.join(DATASET_DIR, 'val/images'),
    'val_lbl': os.path.join(DATASET_DIR, 'val/labels')
}

# Make the folders
for d in dirs.values():
    os.makedirs(d, exist_ok=True)

# Split logic - just taking 40 for training unless we are low on data
split_index = 40 
if len(bg_files) < 50:
    split_index = int(len(bg_files) * 0.8)

train_bg_files = bg_files[:split_index]
val_bg_files = bg_files[split_index:]

def process_dataset(bg_file_list, save_img_dir, save_lbl_dir, desc):
    count = 0
    
    for bg_name in tqdm(bg_file_list, desc=desc):
        try:
            bg_path = os.path.join(BG_SOURCE_DIR, bg_name)
            bg_img = Image.open(bg_path).convert("RGBA")
            bg_w, bg_h = bg_img.size
        except Exception as e:
            # Skip bad images
            continue

        for logo_name in logo_files:
            try:
                # Figure out the ID based on the group map
                raw_name = os.path.splitext(logo_name)[0]
                target_label = class_mapper[raw_name]
                class_id = final_class_names.index(target_label)
                
                logo_path = os.path.join(LOGO_SOURCE_DIR, logo_name)
                logo_img = Image.open(logo_path).convert("RGBA")

                # Random scaling
                scale = random.uniform(0.05, 0.15)
                new_w = int(bg_w * scale)
                aspect = logo_img.height / logo_img.width
                new_h = int(new_w * aspect)

                logo_resized = logo_img.resize((new_w, new_h), Image.Resampling.LANCZOS)

                # Find a spot to paste it
                max_x, max_y = bg_w - new_w, bg_h - new_h
                if max_x < 0 or max_y < 0: continue

                x = random.randint(0, max_x)
                y = random.randint(0, max_y)

                comp_img = bg_img.copy()
                comp_img.paste(logo_resized, (x, y), logo_resized)

                # Save the image
                clean_bg = os.path.splitext(bg_name)[0]
                clean_logo = os.path.splitext(logo_name)[0]
                filename = f"{clean_bg}_{clean_logo}"
                
                comp_img.convert("RGB").save(os.path.join(save_img_dir, f"{filename}.jpg"), quality=85)

                # Save the YOLO label
                x_center = (x + new_w/2) / bg_w
                y_center = (y + new_h/2) / bg_h
                w_norm = new_w / bg_w
                h_norm = new_h / bg_h

                with open(os.path.join(save_lbl_dir, f"{filename}.txt"), "w") as f:
                    f.write(f"{class_id} {x_center} {y_center} {w_norm} {h_norm}")

                count += 1
            except Exception as e:
                continue
    return count

process_dataset(train_bg_files, dirs['train_img'], dirs['train_lbl'], "Generating Train")
process_dataset(val_bg_files, dirs['val_img'], dirs['val_lbl'], "Generating Val")

# ==========================================
# YAML Creation
# ==========================================
print("\nCreating data.yaml configuration...")

abs_dataset_dir = os.path.abspath(DATASET_DIR)

# Using the compacted list of names we generated earlier
yaml_content = {
    'path': abs_dataset_dir,
    'train': 'train/images',
    'val': 'val/images',
    'nc': len(final_class_names), 
    'names': final_class_names    
}

yaml_path = os.path.join(WORK_DIR, 'data.yaml')
with open(yaml_path, 'w') as f:
    yaml.dump(yaml_content, f)

print(f"Dataset ready. Config saved to {yaml_path}")