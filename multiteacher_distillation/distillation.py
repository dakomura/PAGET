"""
PAGET: Distillation Dataset Generation

This module provides the core function for generating training datasets
by aggregating predictions from multiple teacher models.
"""

import os
import numpy as np
import scipy.io
import cv2
import torch
from PIL import Image
from typing import Dict, List, Any

from .constants import (
    BG, STR, TUM, TUM_N, FIB, MIT,
    TISSUE_CLASSES, HOVERNET_CONNECTIVE
)
from .segpath_models import predict_each, DEVICE
from .utils import find_frequent_value, colorlabel, get_mask


def make_data(hefile: str,
              matfile: str,
              outfile_he: str,
              outfile_label: str,
              outfile_inst: str,
              outfile_labelimg: str,
              otsu: Dict[str, float],
              midog_data: List,
              models: List[List],
              modelinfo: Dict,
              transform: Any = None):
    """
    Generate dataset for a single image using hierarchical multi-teacher prediction.
    
    This function:
    1. Loads the H&E image and HoverNet results
    2. Runs hierarchical SegPath prediction
    3. Aggregates nucleus-level classifications
    4. Integrates mitosis detection from MIDOG++
    5. Sets stroma using Otsu thresholding
    6. Saves outputs at 20x magnification
    
    Args:
        hefile: H&E image file path
        matfile: HoverNet .mat file path
        outfile_he: Output H&E image path
        outfile_label: Output label mask path
        outfile_inst: Output instance map path
        outfile_labelimg: Output color visualization path
        otsu: Otsu threshold dictionary
        midog_data: MIDOG++ detection results
        models: Loaded SegPath models (hierarchical)
        modelinfo: Model configuration
        transform: Optional transform function
    """
    if os.path.exists(outfile_he):
        print(f"Skipping {outfile_he} (already exists)")
        return
    
    key = os.path.basename(os.path.dirname(hefile))
    if key not in otsu.keys():
        print(f"Warning: {key} not found in Otsu thresholds")
        return
    
    th = otsu[key]
    
    # Load H&E image
    he = Image.open(hefile)
    he_array = np.array(he)
    
    # Load HoverNet results
    mat = scipy.io.loadmat(matfile)
    inst_map = mat['inst_map']
    inst_type = mat['inst_type']
    cnum = np.min([np.max(inst_map), len(inst_type)])
    
    # Prepare input tensor for SegPath models
    # Convert to tensor: (1, C, H, W), normalized to [0, 1]
    x_tensor = torch.from_numpy(he_array).permute(2, 0, 1).unsqueeze(0).half().to(DEVICE) / 255.0
    
    # Run hierarchical SegPath prediction
    ox, oy = he_array.shape[0], he_array.shape[1]
    seg = predict_each(x_tensor, models, ox, oy, transform).squeeze()
    
    # Initialize output arrays
    new_seg = np.zeros_like(seg)
    new_inst = np.zeros(seg.shape, dtype=np.uint16)
    
    # Set tissue-level labels
    for tissue in TISSUE_CLASSES:
        new_seg[seg == tissue] = tissue
    
    # Hierarchical nucleus-level classification
    for cid in range(1, cnum + 1):
        inst = inst_type[cid - 1][0]
        res = seg[inst_map == cid]
        freq, zero_check = find_frequent_value(res)
        
        # Refinement rules
        if freq == TUM and zero_check:
            freq = TUM_N  # Epithelial cell nucleus
        elif inst == HOVERNET_CONNECTIVE and zero_check:
            freq = FIB    # Fibroblast
        
        new_seg[inst_map == cid] = freq
        new_inst[inst_map == cid] = cid
    
    # Integrate mitosis detection
    mitosis_mask, mit_pos = get_mask(he_array, seg, midog_data)
    for m in range(1, np.amax(mitosis_mask) + 1):
        mit_inst = new_inst[mit_pos[m - 1]]
        if mit_inst > 0:
            new_seg[new_inst == mit_inst] = MIT
        else:
            new_inst[mitosis_mask == m] = cnum + m
            new_seg[mitosis_mask == m] = MIT
    
    # Set stroma using Otsu thresholding
    gray_image = cv2.cvtColor(he_array, cv2.COLOR_RGB2GRAY)
    gray_image = cv2.GaussianBlur(gray_image, (15, 15), 0)
    condition = (gray_image < th) & (new_seg == BG)
    new_seg[condition] = STR
    
    # Save outputs (20x magnification)
    os.makedirs(os.path.dirname(outfile_he), exist_ok=True)
    
    he_resized = he.resize((492, 492), Image.LANCZOS)
    he_resized.save(outfile_he)
    
    im = Image.fromarray(colorlabel(new_seg[::2, ::2], modelinfo))
    im.save(outfile_labelimg)
    
    cv2.imwrite(outfile_label, new_seg[::2, ::2])
    np.save(outfile_inst, new_inst[::2, ::2])

