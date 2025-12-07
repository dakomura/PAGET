# PAGET: Hierarchical Multi-Teacher Knowledge Distillation for Comprehensive Tumor Microenvironment Segmentation

Official implementation of **PAGET** (Pathological image segmentation via AGgrEgated Teachers), a hierarchical multi-teacher knowledge distillation framework for comprehensive tumor microenvironment (TME) segmentation from H&E-stained histopathology images.

## Overview

PAGET enables simultaneous segmentation of **13 TME components** from a single efficient model through hierarchical aggregation of multiple specialized teacher models. Our key contributions include:

- **Comprehensive TME Segmentation**: First system enabling simultaneous 13-class TME segmentation from standard H&E slides
- **Hierarchical Knowledge Aggregation**: Biologically principled aggregation strategy that preserves taxonomic relationships during knowledge transfer
- **Dual Model Variants**: PAGET-S for rapid semantic segmentation and PAGET-H for detailed panoptic segmentation

### Supported Classes

| Category | Classes |
|----------|---------|
| **Tissue** | Stroma, Smooth Muscle, Epithelium, Red Blood Cells |
| **Cell** | Endothelium, Lymphocyte, Plasma Cell, Myeloid Cell, Eosinophil, Neutrophil, Epithelial Cell, Fibroblast, Mitotic Cell |

## Cell Hierarchy-Aware Aggregated Distillation

The core innovation of PAGET is the hierarchical aggregation algorithm that preserves biological relationships during knowledge transfer from multiple specialized teacher models.

### Four-Level Biological Hierarchy

Our aggregation follows a four-level hierarchical classification scheme reflecting the natural taxonomy of cellular components:

```
Level 1 - Tissue Context
├── Smooth Muscle
├── Epithelial Tissue
└── Stroma (default)

Level 2 - Major Cell Categories
├── Leukocytes
├── Endothelial Cells
└── Red Blood Cells

Level 3 - Leukocyte Subtypes
├── Lymphocytes
├── Plasma Cells
└── Myeloid Cells

Level 4 - Granulocyte Subtypes
├── Eosinophils
└── Neutrophils
```

### Teacher Model Ensemble

PAGET aggregates predictions from multiple specialized teacher models:

| Teacher | Target | Training Data |
|---------|--------|---------------|
| **SegPath** | Epithelium, Smooth Muscle, Endothelium, RBC, Immune Cells | IHC-restaining |
| **[HoverNet](https://github.com/vqdang/hover_net)** | Nucleus Instance Segmentation & Classification | PanNuke |
| **[MIDOG++](https://github.com/DeepMicroscopy/MIDOG_reference_docker)** | Mitosis Detection | Multi-scanner MIDOG++ |
| **Granulocyte Models** | Neutrophils, Eosinophils | IHC (MPO/ECP) restaining |

### Hierarchical Aggregation Algorithm

The aggregation proceeds through the following steps:

1. **Spatial Structure Initialization**: Identify nucleus instances using HoverNet and background pixels using Otsu thresholding

2. **Tissue-Level Classification**: Assign tissue labels (smooth muscle, epithelium, or stroma) to non-nucleus pixels

3. **Hierarchical Cellular Classification**: For each nucleus, aggregate pixel-level logits and assign labels based on the deepest level in the hierarchy with positive predictions

4. **Mitosis Integration**: Convert MIDOG++ detections to regions and reclassify overlapping nuclei as mitotic

## Installation

### Requirements

- Python >= 3.8
- PyTorch >= 1.10
- mmsegmentation >= 1.0.0 (for training only)

### Setup

```bash
pip install joblib scipy scikit-image opencv-python pillow pyyaml
```

## Dataset Generation

### Prerequisites

Prepare predictions from multiple teacher models. Each teacher model is trained independently and produces separate predictions.

#### 1. SegPath Models (`.pth` files)

Multiple SegPath models trained on IHC-restaining data, each specialized for different tissue/cell types. Each model is a PyTorch segmentation model (e.g., U-Net, DeepLabV3+).

**Model Requirements:**
- PyTorch model with `.predict()` method
- Input: tensor (batch, C, H, W), normalized to [0, 1]
- Output: logits (batch, 1, H, W), positive values indicate positive prediction

**Configuration in `config.yaml`:**
```yaml
teachers:
  segpath:
    modeldir: "/path/to/models"
    hierarchy:
      - ["sm", "tum"]           # Level 1: Tissue
      - ["leu", "endo", "rbc"]  # Level 2: Major cells
      - ["lym", "pls", "mye"]   # Level 3: Leukocyte subtypes
      - ["eos", "neu"]          # Level 4: Granulocyte subtypes
    info:
      - cell: "sm"
        name: "Smooth Muscle"
        color: [255, 122, 252]
        path: ["sm_model.pth"]  # Can be multiple for ensemble
      # ... other cell types
```

**Output class IDs (after hierarchical aggregation):**
- 0: background, 1: stroma, 2: smooth muscle, 3: epithelium
- 4: leukocyte, 5: endothelium, 6: red blood cells
- 7: lymphocyte, 8: plasma cell, 9: myeloid cell
- 10: eosinophil, 11: neutrophil

#### 2. HoverNet (`.mat` files)

Nuclear instance segmentation using [HoverNet](https://github.com/vqdang/hover_net). We used the following configuration:

```bash
python run_infer.py \
    --model_path=hovernet_fast_pannuke_type_tf2pytorch.tar \
    --type_info_path=type_info.json \
    --nr_types=6 \
    --model_mode=fast \
    tile \
    --input_dir=/path/to/input \
    --output_dir=/path/to/output
```

**Important settings:**
- `model_mode=fast`: Fast inference mode
- `nr_types=6`: PanNuke 6-class classification (background, neoplastic, inflammatory, connective, dead, non-neoplastic epithelial)
- Model: `hovernet_fast_pannuke_type_tf2pytorch.tar` (PanNuke pretrained)

**Output format** (`.mat` file):
```python
import scipy.io
mat = scipy.io.loadmat('image.mat')
inst_map = mat['inst_map']   # (H, W) - instance ID per pixel (0=background)
inst_type = mat['inst_type']  # (N, 1) - class ID for each nucleus instance
# inst_type values: 1=neoplastic, 2=inflammatory, 3=connective, 4=dead, 5=non-neoplastic
```

#### 3. MIDOG++ (`.pkl` files)

Mitosis detection using [MIDOG++](https://github.com/DeepMicroscopy/MIDOG_reference_docker).

**Output format:**
```python
import pickle

# Expected format
midog_data = {
    '/path/to/image_HE.png': {
        'points': [
            {'point': [x, y, z], 'probability': 0.85},
            ...
        ]
    }
}

with open('cancer_type.pkl', 'wb') as f:
    pickle.dump(midog_data, f)
```

#### 4. Otsu Thresholds (`.csv` file)

Pre-computed Otsu thresholds for background detection:

```csv
slide_id,threshold
2021.10.18-xxx,180.5
2021.10.18-yyy,175.2
```

### Configuration

Edit `multiteacher_distillation/config.yaml`:

```yaml
data:
  base_dir: "/path/to/your/he_images"
  otsu_csv: "/path/to/otsu_thresholds.csv"

teachers:
  # SegPath models (see config.yaml for full hierarchy configuration)
  segpath:
    modeldir: "/path/to/segpath/models"
    hierarchy:
      - ["sm", "tum"]
      - ["leu", "endo", "rbc"]
      - ["lym", "pls", "mye"]
      - ["eos", "neu"]
    info:
      # ... cell type configurations (see config.yaml)
  
  hovernet_result_dir: "/path/to/hovernet/predictions"
  midog_result_dir: "/path/to/midog/predictions"

output:
  dataset_dir: "/path/to/output/dataset"

processing:
  midog_confidence_threshold: 0.75
  midog_confidence_threshold_low: 0.5
```

### Run Dataset Generation

```bash
cd /path/to/PAGET
python -m multiteacher_distillation.main <cancer_type> --config multiteacher_distillation/config.yaml
```

**Examples:**
```bash
python -m multiteacher_distillation.main breast --config multiteacher_distillation/config.yaml
python -m multiteacher_distillation.main colon --config multiteacher_distillation/config.yaml
```

### Output Files

For each input H&E image, the script generates:

| File | Description |
|------|-------------|
| `*_20x_HE.png` | Resized H&E image |
| `*_20x_mask.png` | Segmentation mask (class labels) |
| `*_20x_inst.npy` | Instance map |
| `*_20x_mask_img.png` | Color-coded visualization |

## Student Model Training

Training uses [mmsegmentation](https://github.com/open-mmlab/mmsegmentation) with SegFormer architecture.

### Setup

1. Install mmsegmentation following the [official guide](https://mmsegmentation.readthedocs.io/en/latest/get_started.html)

2. Copy custom files:
```bash
cp train/mmsegmentation/mmseg/datasets/segpathV2.py /path/to/mmsegmentation/mmseg/datasets/
cp train/mmsegmentation/configs/_base_/datasets/segpathV2.py /path/to/mmsegmentation/configs/_base_/datasets/
cp train/mmsegmentation/configs/segformer/* /path/to/mmsegmentation/configs/segformer/
```

3. Register the dataset in `/path/to/mmsegmentation/mmseg/datasets/__init__.py`

### Run Training

```bash
cd /path/to/mmsegmentation
bash tools/dist_train.sh configs/segformer/segformer_mit-b5_8xb1-480k_segpathV2.py 8
```

## References

- **HoverNet**: Graham, S., et al. "Hover-Net: Simultaneous segmentation and classification of nuclei in multi-tissue histology images." Medical Image Analysis (2019). [GitHub](https://github.com/vqdang/hover_net)
- **MIDOG++**: Aubreville, M., et al. "Mitosis domain generalization in histopathology images—the MIDOG challenge." Medical Image Analysis (2023). [GitHub](https://github.com/DeepMicroscopy/MIDOG_reference_docker)

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
