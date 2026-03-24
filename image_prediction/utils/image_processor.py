"""
image_processor.py — Image Preprocessing for CNN Condition Detection
=====================================================================
Handles all image loading, resizing, normalization, and preprocessing
required for the MobileNetV2-based condition classifier.
"""

import numpy as np
from PIL import Image
import io

# ─── Try importing TensorFlow (graceful fallback) ───────────────
try:
    import tensorflow as tf
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False


class ImageProcessor:
    """
    Preprocesses car images for the CNN condition classifier.
    
    Workflow:
    1. Load image from file path or bytes
    2. Resize to 224x224 (MobileNetV2 input size)
    3. Convert to RGB if needed
    4. Apply MobileNetV2-specific preprocessing
    5. Return numpy array ready for model prediction
    """
    
    # ─── Target image dimensions ─────────────────────────────────
    TARGET_SIZE = (224, 224)
    
    @staticmethod
    def load_image(image_source):
        """
        Load an image from various sources.
        
        Args:
            image_source: Can be a file path (str), bytes, BytesIO,
                         or a PIL Image object
        
        Returns:
            PIL.Image: Loaded image in RGB mode
        """
        if isinstance(image_source, Image.Image):
            img = image_source
        elif isinstance(image_source, bytes):
            img = Image.open(io.BytesIO(image_source))
        elif isinstance(image_source, io.BytesIO):
            img = Image.open(image_source)
        elif isinstance(image_source, str):
            img = Image.open(image_source)
        else:
            # ─── Try treating as file-like object (Streamlit UploadedFile)
            img = Image.open(image_source)
        
        # ─── Ensure RGB mode ────────────────────────────────────
        if img.mode != "RGB":
            img = img.convert("RGB")
        
        return img
    
    @staticmethod
    def preprocess_for_cnn(image):
        """
        Preprocess image for MobileNetV2 prediction.
        
        Steps:
        1. Resize to 224x224
        2. Convert to numpy array
        3. Expand dimensions for batch input
        4. Apply MobileNetV2 preprocessing (scales to [-1, 1])
        
        Args:
            image: PIL Image or file-like object
        
        Returns:
            np.ndarray: Preprocessed image array of shape (1, 224, 224, 3)
        """
        # ─── Load if not already a PIL Image ────────────────────
        if not isinstance(image, Image.Image):
            image = ImageProcessor.load_image(image)
        
        # ─── Resize to target dimensions ────────────────────────
        image = image.resize(ImageProcessor.TARGET_SIZE, Image.Resampling.LANCZOS)
        
        # ─── Convert to numpy array ─────────────────────────────
        img_array = np.array(image, dtype=np.float32)
        
        # ─── Expand dimensions to create batch of 1 ─────────────
        img_array = np.expand_dims(img_array, axis=0)
        
        # ─── Apply MobileNetV2-specific preprocessing ───────────
        if TF_AVAILABLE:
            img_array = preprocess_input(img_array)
        else:
            # ─── Manual normalization to [-1, 1] range ───────────
            img_array = (img_array / 127.5) - 1.0
        
        return img_array
    
    @staticmethod
    def get_image_display(image, max_width=400):
        """
        Resize image for display in Streamlit UI.
        
        Maintains aspect ratio while limiting width.
        
        Args:
            image: PIL Image
            max_width: Maximum display width in pixels
            
        Returns:
            PIL.Image: Resized image for display
        """
        if not isinstance(image, Image.Image):
            image = ImageProcessor.load_image(image)
        
        # ─── Maintain aspect ratio ──────────────────────────────
        w, h = image.size
        if w > max_width:
            ratio = max_width / w
            new_size = (max_width, int(h * ratio))
            image = image.resize(new_size, Image.Resampling.LANCZOS)
        
        return image
    
    @staticmethod
    def extract_image_features(image):
        """
        Extract basic image features for additional analysis.
        
        Computes simple statistics that can aid condition assessment:
        - Average brightness
        - Color variance (higher = more diverse/damaged)
        - Edge density (more edges = more scratch/damage marks)
        
        Args:
            image: PIL Image
            
        Returns:
            dict: Image feature statistics
        """
        if not isinstance(image, Image.Image):
            image = ImageProcessor.load_image(image)
        
        img_array = np.array(image.resize((224, 224)), dtype=np.float32)
        
        # ─── Brightness (average pixel intensity) ────────────────
        brightness = np.mean(img_array) / 255.0
        
        # ─── Color variance ──────────────────────────────────────
        color_var = np.std(img_array) / 255.0
        
        # ─── Edge density using gradient magnitude ───────────────
        gray = np.mean(img_array, axis=2)
        gx = np.diff(gray, axis=1)
        gy = np.diff(gray, axis=0)
        # Align shapes for computation
        min_h = min(gx.shape[0], gy.shape[0])
        min_w = min(gx.shape[1], gy.shape[1])
        edge_mag = np.sqrt(gx[:min_h, :min_w]**2 + gy[:min_h, :min_w]**2)
        edge_density = np.mean(edge_mag) / 255.0
        
        return {
            "brightness": round(float(brightness), 4),
            "color_variance": round(float(color_var), 4),
            "edge_density": round(float(edge_density), 4)
        }
