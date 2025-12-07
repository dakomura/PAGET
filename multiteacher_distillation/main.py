"""
PAGET: Cell Hierarchy-Aware Distillation - Main Entry Point

This script aggregates predictions from multiple teacher models (SegPath, HoverNet, MIDOG++)
hierarchically to generate training datasets for PAGET.

Usage:
    python -m multiteacher_distillation.main <cancer_type> [--config config.yaml]
    
Examples:
    python -m multiteacher_distillation.main breast --config config.yaml
    python -m multiteacher_distillation.main colon --config config.yaml
"""

import argparse
import os
import glob
import pickle

from .utils import load_config
from .segpath_models import init_models
from .distillation import make_data


def main():
    parser = argparse.ArgumentParser(
        description='PAGET: Cell Hierarchy-Aware Distillation Dataset Generation'
    )
    parser.add_argument('cancer_type', type=str,
                        help='Cancer type (e.g., breast, colon)')
    parser.add_argument('--config', type=str, default='config.yaml',
                        help='Path to configuration file')
    
    args = parser.parse_args()
    config = load_config(args.config)
    ab = args.cancer_type
    
    print(f"Cancer type: {ab}")
    
    # Get paths from configuration
    base_dir = config['data']['base_dir']
    otsu_csv = config['data']['otsu_csv']
    hovernet_dir = config['teachers']['hovernet_result_dir']
    midog_dir = config['teachers']['midog_result_dir']
    output_dir = config['output']['dataset_dir']
    
    # Load SegPath model configuration
    modelinfo = config['teachers']['segpath']
    
    # Initialize SegPath models
    models = init_models(modelinfo)
    
    # Load Otsu thresholds
    otsu = {}
    print("Reading Otsu thresholds...")
    if os.path.exists(otsu_csv):
        for i, line in enumerate(open(otsu_csv)):
            if i == 0:
                continue
            data = line.rstrip().split(",")
            otsu[data[0]] = float(data[1])
    print(f"Loaded {len(otsu)} thresholds")
    
    # Get H&E files
    hefiles = glob.glob(os.path.join(base_dir, ab, "*", "*_HE.png"))
    matfiles = [x.replace(base_dir, hovernet_dir).replace("a0", "mat/a0").replace(".png", ".mat")
                for x in hefiles]
    
    # Set output file paths
    outfiles_he = [x.replace(base_dir, output_dir).replace("_HE.png", "_20x_HE.png")
                   for x in hefiles]
    outfiles_label = [x.replace(base_dir, output_dir).replace("_HE.png", "_20x_mask.png")
                      for x in hefiles]
    outfiles_inst = [x.replace(base_dir, output_dir).replace("_HE.png", "_20x_inst.npy")
                     for x in hefiles]
    outfiles_labelimg = [x.replace(base_dir, output_dir).replace("_HE.png", "_20x_mask_img.png")
                         for x in hefiles]
    
    # Load MIDOG++ results
    print("Reading MIDOG++ results...")
    midog_file = os.path.join(midog_dir, f"{ab}.pkl")
    midog_dict = {}
    
    confidence_high = config['processing']['midog_confidence_threshold']
    confidence_low = config['processing']['midog_confidence_threshold_low']
    
    if os.path.exists(midog_file):
        with open(midog_file, "rb") as f:
            midog_data = pickle.load(f)
        
        for k, v in midog_data.items():
            cutoff = confidence_high
            for p in v['points']:
                if len(p) > 0 and p['probability'] > confidence_high:
                    cutoff = confidence_low
            
            for p in v['points']:
                if len(p) > 0 and p['probability'] > cutoff:
                    midog_dict.setdefault(k, []).append([p['point'][:2], p['probability']])
    
    print(f"Loaded {len(midog_dict)} MIDOG++ results")
    
    # Generate dataset (sequential due to GPU memory constraints)
    print(f"Processing {len(hefiles)} images...")
    
    for hefile, matfile, outfile_he, outfile_label, outfile_inst, outfile_labelimg in zip(
            hefiles, matfiles, outfiles_he, outfiles_label, outfiles_inst, outfiles_labelimg):
        make_data(
            hefile, matfile, outfile_he, outfile_label,
            outfile_inst, outfile_labelimg, otsu,
            midog_dict.get(hefile, []), models, modelinfo
        )
    
    print("Done!")


if __name__ == "__main__":
    main()

