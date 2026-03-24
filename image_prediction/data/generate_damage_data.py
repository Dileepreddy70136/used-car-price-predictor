"""
generate_damage_data.py — Generate Synthetic Car Damage Images
==============================================================
Creates synthetic car damage images for CNN training:
  - Good: Clean, bright images with minimal noise
  - Average: Moderate noise, slight discoloration
  - Bad: Heavy noise, scratches, dark spots

Uses programmatic image generation since real damage datasets
require manual collection. In production, replace with actual
Kaggle car damage dataset images.

Note: For a real project, download a car damage dataset from:
  - https://www.kaggle.com/datasets/anujms/car-damage-detection
  - https://www.kaggle.com/datasets/lplenka/coco-car-damage-detection-dataset
"""

import os
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance

# ─── Add parent directory to path for config import ──────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DAMAGE_IMG_DIR, IMG_SIZE

# ─── Number of images per class ─────────────────────────────────
IMAGES_PER_CLASS = 200

# ─── Car colors (RGB base colors) ───────────────────────────────
CAR_COLORS = [
    (200, 200, 210),  # Silver
    (40, 40, 45),     # Black
    (220, 220, 225),  # White
    (180, 30, 30),    # Red
    (30, 60, 150),    # Blue
    (50, 120, 50),    # Green
    (180, 150, 50),   # Gold
    (100, 100, 110),  # Grey
]


def create_base_car_image(size=(224, 224)):
    """
    Create a base car-like image with solid car color and simple shapes.
    
    This simulates a car body panel photograph taken from close up.
    We generate abstract geometric shapes that mimic car surfaces.
    
    Args:
        size: Tuple of (width, height)
    
    Returns:
        PIL.Image: Base car image
    """
    # ─── Random car color ────────────────────────────────────────
    base_color = CAR_COLORS[np.random.randint(0, len(CAR_COLORS))]
    
    # ─── Create image with gradient background ───────────────────
    img = Image.new("RGB", size, base_color)
    draw = ImageDraw.Draw(img)
    
    # ─── Add subtle gradient to simulate car body curvature ──────
    for y in range(size[1]):
        factor = 0.85 + 0.3 * (y / size[1])
        shade = tuple(min(255, int(c * factor)) for c in base_color)
        draw.line([(0, y), (size[0], y)], fill=shade)
    
    # ─── Add some car-like features (panel lines, edges) ─────────
    for _ in range(np.random.randint(1, 4)):
        x1 = np.random.randint(0, size[0])
        y1 = np.random.randint(0, size[1])
        x2 = x1 + np.random.randint(30, 120)
        y2 = y1 + np.random.randint(-5, 5)
        line_color = tuple(max(0, c - 20) for c in base_color)
        draw.line([(x1, y1), (x2, y2)], fill=line_color, width=1)
    
    # ─── Add reflection highlights ───────────────────────────────
    for _ in range(np.random.randint(2, 5)):
        rx = np.random.randint(20, size[0] - 20)
        ry = np.random.randint(20, size[1] - 20)
        rw = np.random.randint(10, 40)
        rh = np.random.randint(5, 15)
        highlight = tuple(min(255, c + 40) for c in base_color)
        draw.ellipse([(rx, ry), (rx + rw, ry + rh)], fill=highlight)
    
    return img


def generate_good_image():
    """
    Generate a 'Good Condition' car image.
    
    Characteristics:
    - Clean, bright surface
    - Smooth appearance
    - Good lighting
    - Slight brightness enhancement
    """
    img = create_base_car_image()
    
    # ─── Enhance brightness slightly (well-maintained look) ──────
    enhancer = ImageEnhance.Brightness(img)
    img = enhancer.enhance(np.random.uniform(1.05, 1.2))
    
    # ─── Enhance color saturation ────────────────────────────────
    enhancer = ImageEnhance.Color(img)
    img = enhancer.enhance(np.random.uniform(1.0, 1.3))
    
    # ─── Slight sharpening ───────────────────────────────────────
    img = img.filter(ImageFilter.SMOOTH)
    
    return img


def generate_average_image():
    """
    Generate an 'Average Condition' car image.
    
    Characteristics:
    - Some noise/grain
    - Minor scratches
    - Slight fading/discoloration
    - Minor dirt spots
    """
    img = create_base_car_image()
    draw = ImageDraw.Draw(img)
    
    # ─── Add minor scratches (thin lines) ────────────────────────
    for _ in range(np.random.randint(3, 8)):
        x1 = np.random.randint(0, 200)
        y1 = np.random.randint(0, 200)
        length = np.random.randint(20, 80)
        angle = np.random.uniform(0, 3.14)
        x2 = int(x1 + length * np.cos(angle))
        y2 = int(y1 + length * np.sin(angle))
        scratch_color = tuple(np.random.randint(150, 200) for _ in range(3))
        draw.line([(x1, y1), (x2, y2)], fill=scratch_color, width=1)
    
    # ─── Add small dirt spots ────────────────────────────────────
    for _ in range(np.random.randint(5, 15)):
        cx = np.random.randint(10, 214)
        cy = np.random.randint(10, 214)
        r = np.random.randint(2, 6)
        spot_color = tuple(np.random.randint(60, 100) for _ in range(3))
        draw.ellipse([(cx-r, cy-r), (cx+r, cy+r)], fill=spot_color)
    
    # ─── Reduce brightness slightly (aging effect) ───────────────
    enhancer = ImageEnhance.Brightness(img)
    img = enhancer.enhance(np.random.uniform(0.8, 0.95))
    
    # ─── Add slight noise ────────────────────────────────────────
    arr = np.array(img, dtype=np.float32)
    noise = np.random.normal(0, 8, arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    
    return img


def generate_bad_image():
    """
    Generate a 'Bad Condition' car image.
    
    Characteristics:
    - Heavy damage marks (dents, deep scratches)
    - Rust spots (orange/brown patches)
    - Significant noise
    - Dark/faded appearance
    - Cracks and chips
    """
    img = create_base_car_image()
    draw = ImageDraw.Draw(img)
    
    # ─── Add deep scratches ──────────────────────────────────────
    for _ in range(np.random.randint(5, 15)):
        x1 = np.random.randint(0, 200)
        y1 = np.random.randint(0, 200)
        length = np.random.randint(30, 120)
        angle = np.random.uniform(0, 3.14)
        x2 = int(x1 + length * np.cos(angle))
        y2 = int(y1 + length * np.sin(angle))
        scratch_color = tuple(np.random.randint(100, 160) for _ in range(3))
        draw.line([(x1, y1), (x2, y2)], fill=scratch_color, width=np.random.randint(1, 3))
    
    # ─── Add large dent marks (dark irregular shapes) ────────────
    for _ in range(np.random.randint(2, 6)):
        cx = np.random.randint(30, 194)
        cy = np.random.randint(30, 194)
        rx = np.random.randint(10, 30)
        ry = np.random.randint(8, 25)
        dent_color = tuple(np.random.randint(30, 70) for _ in range(3))
        draw.ellipse([(cx-rx, cy-ry), (cx+rx, cy+ry)], fill=dent_color)
    
    # ─── Add rust spots (orange/brown) ───────────────────────────
    for _ in range(np.random.randint(3, 10)):
        rx = np.random.randint(10, 214)
        ry = np.random.randint(10, 214)
        r = np.random.randint(5, 18)
        rust_r = np.random.randint(140, 200)
        rust_g = np.random.randint(60, 110)
        rust_b = np.random.randint(20, 50)
        draw.ellipse([(rx-r, ry-r), (rx+r, ry+r)], fill=(rust_r, rust_g, rust_b))
    
    # ─── Add crack lines ────────────────────────────────────────
    for _ in range(np.random.randint(2, 5)):
        points = []
        x, y = np.random.randint(20, 200), np.random.randint(20, 200)
        for _ in range(np.random.randint(3, 7)):
            x += np.random.randint(-20, 20)
            y += np.random.randint(-20, 20)
            points.append((max(0, min(223, x)), max(0, min(223, y))))
        if len(points) >= 2:
            draw.line(points, fill=(40, 40, 40), width=2)
    
    # ─── Reduce brightness significantly ─────────────────────────
    enhancer = ImageEnhance.Brightness(img)
    img = enhancer.enhance(np.random.uniform(0.55, 0.75))
    
    # ─── Reduce color saturation (faded look) ────────────────────
    enhancer = ImageEnhance.Color(img)
    img = enhancer.enhance(np.random.uniform(0.5, 0.7))
    
    # ─── Add heavy noise ─────────────────────────────────────────
    arr = np.array(img, dtype=np.float32)
    noise = np.random.normal(0, 18, arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    
    return img


def generate_all_images():
    """
    Generate all training images for the three condition classes.
    Creates IMAGES_PER_CLASS images for each of: good, average, bad.
    """
    print("=" * 60)
    print("  GENERATING SYNTHETIC CAR DAMAGE IMAGES")
    print("=" * 60)
    
    generators = {
        "good": generate_good_image,
        "average": generate_average_image,
        "bad": generate_bad_image
    }
    
    for condition, gen_func in generators.items():
        class_dir = os.path.join(DAMAGE_IMG_DIR, condition)
        os.makedirs(class_dir, exist_ok=True)
        
        print(f"\n  Generating {IMAGES_PER_CLASS} '{condition}' images...")
        
        for i in range(IMAGES_PER_CLASS):
            img = gen_func()
            img_path = os.path.join(class_dir, f"{condition}_{i+1:04d}.jpg")
            img.save(img_path, "JPEG", quality=90)
            
            # ─── Progress indicator ──────────────────────────────
            if (i + 1) % 50 == 0:
                print(f"    Created {i + 1}/{IMAGES_PER_CLASS}")
    
    total = IMAGES_PER_CLASS * 3
    print(f"\n  Total images generated: {total}")
    print(f"  Saved to: {DAMAGE_IMG_DIR}")
    print("  Done!")


# ─── Main execution ─────────────────────────────────────────────
if __name__ == "__main__":
    generate_all_images()
