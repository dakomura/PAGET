"""
PAGET: Pathological image segmentation via AGgrEgated Teachers

Multi-teacher Distillation Module

This package provides tools for generating training datasets by aggregating
predictions from multiple specialized teacher models (SegPath, HoverNet, MIDOG++)
following a four-level biological hierarchy.

Modules:
    constants: Class ID definitions and hierarchy groups
    segpath_models: SegPath model loading and prediction
    utils: Utility functions (config, visualization, mitosis detection)
    distillation: Core dataset generation logic
    main: Command-line entry point
"""

from .constants import (
    BG, STR, SM, TUM, LEU, ENDO, RBC,
    LYM, PLS, MYE, EOS, NEU,
    TUM_N, FIB, MIT,
    TISSUE_CLASSES, CELL_CLASSES, LEUKOCYTE_SUBTYPES,
    HOVERNET_CONNECTIVE
)

from .segpath_models import (
    load_model,
    get_pred,
    get_encoding,
    update_pr,
    predict_each,
    init_models
)

from .utils import (
    load_config,
    find_frequent_value,
    colorlabel,
    get_mask
)

from .distillation import make_data

__all__ = [
    # Constants
    'BG', 'STR', 'SM', 'TUM', 'LEU', 'ENDO', 'RBC',
    'LYM', 'PLS', 'MYE', 'EOS', 'NEU',
    'TUM_N', 'FIB', 'MIT',
    'TISSUE_CLASSES', 'CELL_CLASSES', 'LEUKOCYTE_SUBTYPES',
    'HOVERNET_CONNECTIVE',
    # Functions
    'load_model', 'get_pred', 'get_encoding', 'update_pr',
    'predict_each', 'init_models',
    'load_config', 'find_frequent_value', 'colorlabel', 'get_mask',
    'make_data',
]

