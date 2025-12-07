"""
PAGET: SegPath Model Functions

This module provides functions for loading and running SegPath segmentation models.
Each model is specialized for a specific tissue/cell type and trained on IHC-restaining data.
"""

import os
import numpy as np
import torch
from typing import Dict, List, Any

# Device configuration
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
if DEVICE == 'cuda':
    print("Device:", torch.cuda.get_device_name(0))


def load_model(modelpath: str) -> Any:
    """
    Load a SegPath CNN model for segmentation.
    
    Args:
        modelpath: Path to the model file (.pth or .pt)
        
    Returns:
        Loaded model on GPU (half precision)
    """
    model = torch.load(modelpath).half().to(DEVICE)
    return model


def get_pred(x_tensor: torch.HalfTensor,
             best_model: torch.nn.Module,
             transform: Any = None) -> tuple:
    """
    Run prediction using a single segmentation model.
    
    Args:
        x_tensor: Input data tensor
        best_model: Segmentation model
        transform: Optional transform function applied after prediction
        
    Returns:
        tuple: (prediction logits, None)
    """
    best_model.eval()
    with torch.no_grad():
        pr_mask = best_model.predict(x_tensor)
        if transform is not None:
            pr_mask = transform(pr_mask)
    pr_logit = pr_mask.squeeze().cpu().numpy()
    return (pr_logit, None)


def get_encoding(pr_logits: np.ndarray,
                 layer: List,
                 axis: int = 3,
                 offset: int = 0) -> np.ndarray:
    """
    Encode predictions: assign class ID where logit is maximum and > 0.
    
    For each pixel, if the maximum logit across models exceeds 0 (probability > 50%),
    assign the corresponding class ID.
    
    Args:
        pr_logits: Prediction logits from multiple models, shape (batch, H, W, n_classes)
        layer: List of (cell_name, models) tuples for this hierarchy level
        axis: Axis for max operation (3 for patch, 2 for WSI)
        offset: Class ID offset for this hierarchy level
        
    Returns:
        np.ndarray: Encoded class predictions
    """
    maxcellvalues = np.max(pr_logits, axis=axis)
    
    # Keep only the maximum value per pixel
    pr_logit_layer = (pr_logits - np.stack([maxcellvalues] * len(layer), axis=axis)) == 0
    pr_logit_onlymax = pr_logits * pr_logit_layer
    
    # Threshold at 0 (probability > 50%)
    pr_logit_onlymax = pr_logit_onlymax > 0
    
    # Assign class IDs
    pr_final = np.zeros(pr_logit_onlymax.shape[:-1], dtype=np.int64)
    for k in range(pr_logit_onlymax.shape[-1]):
        if axis == 3:
            pr_final += (k + 1 + offset) * pr_logit_onlymax[:, :, :, k]
        else:
            pr_final += (k + 1 + offset) * pr_logit_onlymax[:, :, k]
    
    return pr_final


def update_pr(pr_final: np.ndarray,
              pr_final_tmp: np.ndarray) -> np.ndarray:
    """
    Update prediction by overwriting with new predictions where they exist.
    
    Lower hierarchy levels override higher levels (more specific wins).
    
    Args:
        pr_final: Current prediction result
        pr_final_tmp: New prediction for this hierarchy level
        
    Returns:
        Updated prediction result
    """
    pr_final[pr_final_tmp > 0] = pr_final_tmp[pr_final_tmp > 0]
    return pr_final


def predict_each(x_tensor: torch.HalfTensor,
                 models: List[List],
                 ox: int,
                 oy: int,
                 transform: Any = None) -> np.ndarray:
    """
    Run hierarchical prediction using all SegPath models.
    
    Processes each hierarchy level sequentially, with lower levels
    overriding higher levels for more specific classification.
    
    Args:
        x_tensor: Input image tensor, shape (batch, C, H, W)
        models: List of hierarchy levels, each containing (cell_name, model_list) tuples
        ox: Output height
        oy: Output width
        transform: Optional transform function
        
    Returns:
        np.ndarray: Final segmentation prediction, shape (batch, H, W)
    """
    offset = 1
    ds = x_tensor.shape[0]
    
    # Initialize logit storage for each hierarchy level
    pr_logits = [np.empty((ds, ox, oy, len(layer)), dtype=np.float16) 
                 for layer in models]
    
    pr_final = np.zeros((ds, ox, oy), dtype=np.uint8)
    
    # Process each hierarchy level
    for i, layer in enumerate(models):
        for j, (cell, ens_models) in enumerate(layer):
            # Ensemble prediction (average if multiple models)
            for q, model in enumerate(ens_models):
                if q == 0:
                    pr_logit, _ = get_pred(x_tensor, model, transform)
                else:
                    pr_logit_tmp, _ = get_pred(x_tensor, model, transform)
                    pr_logit = pr_logit + pr_logit_tmp
            pr_logits[i][:, :, :, j] = pr_logit
        
        # Encode this level and update final prediction
        pr_final_tmp = get_encoding(pr_logits[i], layer, offset=offset)
        offset += len(layer)
        pr_final = update_pr(pr_final, pr_final_tmp)
    
    return pr_final


def init_models(modelinfo: Dict) -> List[List]:
    """
    Load all SegPath models according to hierarchy configuration.
    
    Args:
        modelinfo: Model configuration dictionary with keys:
            - 'modeldir': Base directory for model files
            - 'hierarchy': List of hierarchy levels (list of cell type names)
            - 'info': List of cell type configurations with 'cell', 'name', 'path'
            
    Returns:
        List of hierarchy levels, each containing (cell_name, model_list) tuples
    """
    groups = modelinfo['hierarchy']
    
    print("Loading SegPath models...")
    
    models = []
    for layer in groups:
        models.append([])
        for cell in layer:
            cellinfo = [c for c in modelinfo['info'] if c['cell'] == cell][0]
            best_models = []
            for modelfile in cellinfo['path']:
                print(f"  Loading {cellinfo['name']}: {modelfile}")
                best_models.append(load_model(os.path.join(modelinfo['modeldir'], modelfile)))
            models[-1].append([cell, best_models])
    
    print("Done loading models")
    return models

