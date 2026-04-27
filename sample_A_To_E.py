import os
import cv2
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import shutil
from concurrent.futures import ProcessPoolExecutor
import time

# --- CONFIGURATION ---
DATASET_PATH = "A_E"
SAMPLES_PER_CLASS = 150
NUM_CLUSTERS = 20  # Max clusters per class
# ---------------------

def extract_features(image_path):
    """
    Extracts 4 features: Brightness, Hand Size (Area), Angle, Skin Tone.
    Returns: [brightness, area, angle, skin_tone] or None if failed.
    """
    try:
        # Load image
        img = cv2.imread(image_path)
        if img is None:
            return None

        # 1. Preprocessing
        # Blur slightly to remove noise for better contour detection
        blurred = cv2.GaussianBlur(img, (5, 5), 0)
        gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
        
        # 2. Find Hand Contour
        # OTSU thresholding is usually more robust than fixed 127
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return None
        
        # Assume the largest contour is the hand
        hand_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(hand_contour)
        
        # Filter noise (ignore tiny specks)
        if area < 500: 
            return None

        # 3. Create a Mask for the Hand
        # We want brightness/skin tone of the HAND, not the background
        mask = np.zeros_like(gray)
        cv2.drawContours(mask, [hand_contour], -1, 255, thickness=cv2.FILLED)
        
        # 4. Extract Features
        
        # A) Brightness (Mean intensity of pixels inside the mask)
        mean_val = cv2.mean(gray, mask=mask)
        brightness = mean_val[0]

        # B) Angle (Orientation)
        # We need at least 5 points to fit an ellipse
        if len(hand_contour) >= 5:
            (x, y), (MA, ma), angle = cv2.fitEllipse(hand_contour)
        else:
            angle = 0.0

        # C) Skin Tone (Mean Hue in HSV, masked)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        # Extract Hue channel (0), Saturation (1), Value (2)
        # We calculate mean of Hue and Saturation for better tone representation
        mean_hsv = cv2.mean(hsv, mask=mask)
        skin_tone_h = mean_hsv[0] # Hue
        
        # Return vector: [Brightness, Size, Angle, SkinHue]
        return [brightness, area, angle, skin_tone_h]

    except Exception as e:
        # If any calculation fails (e.g. math error), skip image
        return None

def process_single_class(class_name, root_path, samples_count):
    """
    Handles the logic for a single class: load, cluster, sample, copy.
    """
    class_path = os.path.join(root_path, class_name)
    if not os.path.isdir(class_path):
        return

    images = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    if not images:
        print(f"Skipping {class_name}: No images found.")
        return

    print(f"Processing {class_name}: Extracting features for {len(images)} images...")

    # -- STEP 1: PARALLEL FEATURE EXTRACTION --
    # This replaces the GPU. It uses all CPU cores to process images at once.
    image_paths = [os.path.join(class_path, img) for img in images]
    
    valid_features = []
    valid_paths = []

    # Use ProcessPoolExecutor to max out CPU
    with ProcessPoolExecutor() as executor:
        results = list(executor.map(extract_features, image_paths))

    for path, feats in zip(image_paths, results):
        if feats is not None:
            valid_paths.append(path)
            valid_features.append(feats)

    if len(valid_features) < samples_count:
        print(f"Warning: {class_name} has fewer valid images than requested. Sampling all.")
        selected_paths = valid_paths
    else:
        # -- STEP 2: CLUSTERING (K-Means) --
        # We must normalize features because Area (e.g. 5000) >> Angle (e.g. 90)
        scaler = StandardScaler()
        features_normalized = scaler.fit_transform(valid_features)

        kmeans = KMeans(n_clusters=min(NUM_CLUSTERS, len(valid_features)), random_state=42, n_init=10)
        clusters = kmeans.fit_predict(features_normalized)

        # -- STEP 3: BALANCED SAMPLING --
        selected_indices = []
        unique_clusters = set(clusters)
        
        # Calculate how many to take per cluster to be fair
        base_per_cluster = samples_count // len(unique_clusters)
        remainder = samples_count % len(unique_clusters)

        indices_by_cluster = {c: [i for i, x in enumerate(clusters) if x == c] for c in unique_clusters}

        # First pass: take base amount from each cluster
        for c in unique_clusters:
            cluster_indices = indices_by_cluster[c]
            # Random shuffle to pick random images within the cluster
            np.random.shuffle(cluster_indices)
            
            take_n = base_per_cluster + (1 if remainder > 0 else 0)
            if remainder > 0: remainder -= 1
            
            selected_indices.extend(cluster_indices[:take_n])

        # Fill any gaps if clusters didn't have enough images
        current_selection = set(selected_indices)
        all_indices = set(range(len(valid_paths)))
        remaining_indices = list(all_indices - current_selection)
        
        if len(selected_indices) < samples_count and remaining_indices:
             needed = samples_count - len(selected_indices)
             fillers = np.random.choice(remaining_indices, size=min(needed, len(remaining_indices)), replace=False)
             selected_indices.extend(fillers)

        selected_paths = [valid_paths[i] for i in selected_indices]

    # -- STEP 4: COPY FILES --
    output_class_path = os.path.join(root_path, f"sampled_{class_name}")
    os.makedirs(output_class_path, exist_ok=True)
    
    for src in selected_paths:
        dst = os.path.join(output_class_path, os.path.basename(src))
        shutil.copy(src, dst)

    print(f"Finished {class_name}: Sampled {len(selected_paths)} images.")

def main():
    start_time = time.time()
    
    # Check if dataset exists
    if not os.path.exists(DATASET_PATH):
        print("Error: Dataset path does not exist.")
        return

    classes = os.listdir(DATASET_PATH)
    
    # You can also parallelize the classes themselves if you have many classes
    for class_name in classes:
        process_single_class(class_name, DATASET_PATH, SAMPLES_PER_CLASS)

    print(f"\nTotal execution time: {time.time() - start_time:.2f} seconds")

if __name__ == "__main__":
    # Windows requires this protection for multiprocessing
    main()