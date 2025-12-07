"""
PAGET: Utility Functions

This module provides utility functions for configuration loading,
class aggregation, visualization, and mitosis detection.
"""

import numpy as np
import cv2
import yaml
from collections import Counter
from typing import Dict, List
from skimage import color

from .constants import (
    BG, TUM, CELL_CLASSES, LEUKOCYTE_SUBTYPES, LEU
)


def load_config(config_path: str) -> dict:
    """Load configuration file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def find_frequent_value(arr: np.ndarray) -> tuple:
    """
    Find the most frequent value in the array (excluding 0).
    
    Special rule:
    - If LEU (leukocyte) is the most frequent, prioritize more specific subtypes if present
    
    Args:
        arr: Input array
        
    Returns:
        tuple: (most frequent value, flag indicating whether cell-level classes are absent)
    """
    counts = Counter(arr[arr != 0])
    
    if counts:
        most_common = counts.most_common()
        highest_frequency = most_common[0][1]
        candidates = [value for value, count in most_common if count == highest_frequency]
        
        # Check if any cell-level classes are present
        zero_check = np.sum([counts.get(k, 0) for k in CELL_CLASSES]) == 0
        
        # If LEU is most frequent, prioritize leukocyte subtypes
        if LEU in candidates:
            special_counts = {k: counts[k] for k in counts if k in LEUKOCYTE_SUBTYPES}
            if special_counts:
                special_most_common = max(special_counts, key=special_counts.get)
                return special_most_common, zero_check
        
        return candidates[0], zero_check
    
    return 0, True


def colorlabel(subimg: np.ndarray, modelinfo: Dict) -> np.ndarray:
    """
    Create color-coded (RGB) image from class matrix.
    
    Args:
        subimg: 2D class matrix
        modelinfo: Model info with color definitions
        
    Returns:
        RGB image (H, W, 3)
    """
    cmap2 = [c['color'] for c in modelinfo['info']]
    cmap2.insert(0, [136, 139, 161])  # stroma
    cmap2.append([88, 214, 141])      # epithelial nuclei
    cmap2.append([245, 183, 177])     # connective tissue nuclei
    cmap2.append([0, 0, 255])         # mitosis
    cmap2 = np.array(cmap2) / 255.0
    
    climg = np.insert(subimg, 0, 0, axis=0)
    climg[0, :len(cmap2)+1] = list(range(len(cmap2)+1))
    climg = color.label2rgb(climg, bg_label=0, colors=cmap2)
    return (climg[1:, :, :] * 255).astype(np.uint8)


def get_mask(he: np.ndarray, seg: np.ndarray, midog_data: List) -> tuple:
    """
    Create mitosis mask from MIDOG++ detection results.
    
    Processing:
    1. Extract H&E regions at detection locations
    2. Remove carbon dust (low RGB regions)
    3. Keep only detections within epithelial regions
    
    Args:
        he: H&E image array
        seg: Segmentation result
        midog_data: MIDOG++ detections
        
    Returns:
        tuple: (mitosis mask, mitosis positions)
    """
    radius = 30
    result = np.zeros(he.shape[:2], dtype=np.uint8)
    
    mit_count = 1
    mit_pos = []
    
    for (x, y), _ in midog_data:
        center_coordinates = (int(x), int(y))
        
        # Create circular mask
        mask = np.zeros(he.shape[:2], dtype=np.uint8)
        cv2.circle(mask, center_coordinates, radius, 255, -1)
        
        # Extract region
        masked_image = cv2.bitwise_and(he, he, mask=mask)
        
        # Carbon dust removal (RGB sum <= 40)
        low_rgb_mask = np.sum(masked_image, axis=2) <= 40
        low_rgb_count = np.sum(low_rgb_mask & (mask > 0))
        if low_rgb_count > 3:
            continue
        
        # Otsu thresholding
        _, thresholded = cv2.threshold(
            cv2.cvtColor(masked_image, cv2.COLOR_BGR2GRAY),
            0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        
        contours, _ = cv2.findContours(
            mask - thresholded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        contours = [c for c in contours if cv2.contourArea(c) >= 3]
        
        if len(contours) == 0:
            continue
        
        hull = cv2.convexHull(np.vstack(contours))
        hull_mask = np.zeros(he.shape[:2], dtype=np.uint8)
        cv2.drawContours(hull_mask, [hull], 0, 1, -1)
        
        # Keep only epithelial regions
        res = seg[hull_mask > 0]
        freq, zero_check = find_frequent_value(res)
        if freq == TUM:
            hull_mask[result > 0] = 0
            result = result + hull_mask * mit_count
            mit_count += 1
            mit_pos.append((int(y), int(x)))
    
    return result, mit_pos

