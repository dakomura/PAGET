"""
PAGET: Class ID Definitions and Constants

This module defines class IDs and hierarchy groups for TME segmentation.

Class ID Definitions:
    Tissue-level classes (from SegPath):
        0:  bg      - Background
        1:  str     - Stroma
        2:  sm      - Smooth Muscle
        3:  tum     - Epithelium (Tumor)
        4:  leu     - Leukocyte (general)
        5:  endo    - Endothelium
        6:  rbc     - Red Blood Cells
    
    Cell-level classes (from SegPath, refined by hierarchy):
        7:  lym     - Lymphocyte
        8:  pls     - Plasma Cell
        9:  mye     - Myeloid Cell
        10: eos     - Eosinophil
        11: neu     - Neutrophil
    
    Nucleus-level classes (assigned by aggregation):
        12: tum_n   - Epithelial Cell Nucleus
        13: fib     - Fibroblast
        14: mit     - Mitotic Cell

Four-Level Biological Hierarchy:
    Level 1 - Tissue Context:       [sm(2), tum(3)]
    Level 2 - Major Cell Categories: [leu(4), endo(5), rbc(6)]
    Level 3 - Leukocyte Subtypes:   [lym(7), pls(8), mye(9)]
    Level 4 - Granulocyte Subtypes: [eos(10), neu(11)]
"""

# =============================================================================
# Class ID Definitions
# =============================================================================

# Tissue-level classes (from SegPath)
BG = 0       # Background
STR = 1      # Stroma
SM = 2       # Smooth Muscle
TUM = 3      # Epithelium (Tumor)
LEU = 4      # Leukocyte (general)
ENDO = 5     # Endothelium
RBC = 6      # Red Blood Cells

# Cell-level classes (from SegPath, refined by hierarchy)
LYM = 7      # Lymphocyte
PLS = 8      # Plasma Cell
MYE = 9      # Myeloid Cell
EOS = 10     # Eosinophil
NEU = 11     # Neutrophil

# Nucleus-level classes (assigned by aggregation)
TUM_N = 12   # Epithelial Cell Nucleus
FIB = 13     # Fibroblast
MIT = 14     # Mitotic Cell

# =============================================================================
# Class Groups for Hierarchy
# =============================================================================

TISSUE_CLASSES = [SM, TUM, RBC]
CELL_CLASSES = [LEU, ENDO, RBC, LYM, PLS, MYE, EOS, NEU]
LEUKOCYTE_SUBTYPES = [LYM, PLS, MYE, EOS, NEU]

# HoverNet class mapping
HOVERNET_CONNECTIVE = 3

