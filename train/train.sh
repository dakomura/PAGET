#!/bin/bash
# Run this script from the mmsegmentation installation directory
# after copying the custom config and dataset files

cfg=configs/segformer/segformer_mit-b5_8xb1-480k_segpathV2.py
tools/dist_train.sh \
	$cfg \
	8
