import cv2
import hashlib
import numpy as np
from PIL import Image

# Common image size for both training and dashboard inference (NFR-02)
IMG_SIZE = (224, 224)

def check_image_quality(img_path, blur_thresh=80.0, dark_thresh=45.0):
    """
    Checks if an image is too blurry or too dark.
    Returns: (is_valid, blur_score, brightness_score, message)
    """
    img = cv2.imread(img_path)
    if img is None:
        return False, 0.0, 0.0, "Cannot read image file"

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Laplacian variance measures sharpness; lower means blurrier
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness_score = float(np.mean(gray))

    if blur_score < blur_thresh:
        return False, blur_score, brightness_score, f"Image is blurry (score: {blur_score:.1f})"
    if brightness_score < dark_thresh:
        return False, blur_score, brightness_score, f"Image is too dark (brightness: {brightness_score:.1f})"

    return True, blur_score, brightness_score, "OK"

def get_file_hash(img_path):
    """Generates MD5 hash to catch exact duplicate photos."""
    hasher = hashlib.md5()
    with open(img_path, "rb") as f:
        hasher.update(f.read())
    return hasher.hexdigest()

def load_and_resize(img_path):
    """
    Loads image in RGB and resizes consistently.
    Used in both baseline/CNN training and live inference.
    """
    img = Image.open(img_path).convert("RGB")
    img = img.resize(IMG_SIZE)
    return img