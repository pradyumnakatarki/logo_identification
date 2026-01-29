import os
import json
import shutil
import random
from PIL import Image, ImageEnhance, ImageFilter
from tqdm import tqdm

# ================= CONFIGURATION =================
WORK_DIR = './tv_os_project'
SOURCE_ROOT = './data'
LOGO_SOURCE_DIR = os.path.join(SOURCE_ROOT, 'logos')
BG_SOURCE_DIR = os.path.join(SOURCE_ROOT, 'backgrounds')
OUTPUT_DIR = os.path.join(WORK_DIR, 'classifier_dataset')
CONFUSION_JSON = os.path.join(WORK_DIR, 'confusion_groups.json')

IMGS_PER_CLASS = 200  # Number of variations to generate per logo
IMG_SIZE = 128        # Target image dimensions
# =================================================

# Pre-load background filenames
print("Scanning background directory...")
if not os.path.exists(BG_SOURCE_DIR):
    raise FileNotFoundError(f"Missing background folder: {BG_SOURCE_DIR}")

bg_files = [f for f in os.listdir(BG_SOURCE_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
if not bg_files:
    raise RuntimeError("No background images found. Please add images to ./data/backgrounds")

print(f"Found {len(bg_files)} background images available for sampling.")

def get_random_bg_crop(target_size):
    """
    Selects a random background image and extracts a square crop
    to serve as the backing texture.
    """
    bg_name = random.choice(bg_files)
    bg_path = os.path.join(BG_SOURCE_DIR, bg_name)
    
    try:
        bg = Image.open(bg_path).convert("RGB")
        w, h = bg.size
        
        # Resize background if it's smaller than the target crop
        if w < target_size or h < target_size:
            bg = bg.resize((max(w, target_size), max(h, target_size)))
            w, h = bg.size
            
        # Select random coordinates for the crop
        x = random.randint(0, w - target_size)
        y = random.randint(0, h - target_size)
        
        return bg.crop((x, y, x + target_size, y + target_size))
        
    except Exception:
        # Return a black square if the file is unreadable
        return Image.new("RGB", (target_size, target_size), (0, 0, 0))

def augment_logo(pil_img):
    """
    Composites the logo onto a background with various augmentations
    including rotation, color jitter, and blur.
    """
    # Apply random rotation (-10 to +10 degrees)
    img = pil_img.rotate(random.uniform(-10, 10), resample=Image.BICUBIC, expand=False)
    
    # Randomly adjust brightness and contrast
    if random.random() > 0.5:
        enhancer = ImageEnhance.Brightness(img)
        img = enhancer.enhance(random.uniform(0.8, 1.2))
    if random.random() > 0.5:
        enhancer = ImageEnhance.Contrast(img)
        img = enhancer.enhance(random.uniform(0.8, 1.2))
        
    # Resize logo to fit within the crop (80-95% coverage)
    scale = random.uniform(0.8, 0.95)
    target_w = int(IMG_SIZE * scale)
    aspect = img.height / img.width
    target_h = int(target_w * aspect)
    
    # Boundary check
    if target_h > IMG_SIZE:
        target_h = IMG_SIZE
        target_w = int(target_h / aspect)
        
    img = img.resize((target_w, target_h), Image.Resampling.LANCZOS)
    
    # Load a background patch
    final_bg = get_random_bg_crop(IMG_SIZE)
    
    # Center the logo on the background
    x = (IMG_SIZE - img.width) // 2
    y = (IMG_SIZE - img.height) // 2
    
    if img.mode == 'RGBA':
        final_bg.paste(img, (x, y), img)
    else:
        final_bg.paste(img, (x, y))
        
    # Apply gaussian blur to the composite image
    if random.random() > 0.5:
        final_bg = final_bg.filter(ImageFilter.GaussianBlur(radius=random.uniform(0, 0.8)))
    
    return final_bg

print("Starting classifier dataset generation...")

# Load confusion groups
if not os.path.exists(CONFUSION_JSON):
    raise FileNotFoundError(f"Missing file: {CONFUSION_JSON}. Please run the clustering script first.")

with open(CONFUSION_JSON, 'r') as f:
    groups = json.load(f)

# Flatten the list of groups
target_logos = [logo for group in groups for logo in group]
print(f"Processing {len(target_logos)} logo classes.")

# Prepare output directories
for split in ['train', 'val']:
    path = os.path.join(OUTPUT_DIR, split)
    if os.path.exists(path):
        shutil.rmtree(path)
    os.makedirs(path)

# Generate dataset
for logo_name in tqdm(target_logos, desc="Processing images"):
    logo_filename = f"{logo_name}.png"
    logo_path = os.path.join(LOGO_SOURCE_DIR, logo_filename)
    
    if not os.path.exists(logo_path):
        print(f"Warning: Source logo not found: {logo_path}")
        continue
        
    try:
        raw_img = Image.open(logo_path).convert("RGBA")
        
        for split in ['train', 'val']:
            class_dir = os.path.join(OUTPUT_DIR, split, logo_name)
            os.makedirs(class_dir, exist_ok=True)
            
            # 80/20 train/validation split
            count = int(IMGS_PER_CLASS * 0.8) if split == 'train' else int(IMGS_PER_CLASS * 0.2)
            
            for i in range(count):
                aug_img = augment_logo(raw_img)
                save_path = os.path.join(class_dir, f"{i:04d}.jpg")
                aug_img.save(save_path, quality=90)
                
    except Exception as e:
        print(f"Error processing {logo_name}: {e}")

print(f"\nCompleted. Dataset saved to: {OUTPUT_DIR}")