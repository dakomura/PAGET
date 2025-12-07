# Copyright (c) OpenMMLab. All rights reserved.
from mmseg.registry import DATASETS
from .basesegdataset import BaseSegDataset


@DATASETS.register_module()
class SegPathV2Dataset(BaseSegDataset):
    """SegPathV2 dataset for PAGET.

    17 classes for comprehensive tumor microenvironment segmentation.
    """
    METAINFO = dict(
        classes=('bg', 'str', 'sm', 'tum', 'leu', 'endo',
                 'rbc', 'lym', 'pls', 'mye',
                 'eos', 'neu', 'tum_n', 'fib', 'mit', 'epi', 'epi_n'),
        palette=[[0, 0, 0], [126, 139, 161], [255, 122, 252], [0, 121, 50],
                 [252, 189, 3], [59, 181, 255], [240, 3, 20], [245, 255, 18],
                 [150, 15, 252], [120, 240, 41], [166, 59, 99], [178, 128, 204],
                 [88, 214, 141], [245, 183, 177], [0, 0, 255], [204, 255, 204], [153, 255, 153]])

    def __init__(self,
                 img_suffix='_20x_HE.png',
                 seg_map_suffix='_20x_mask.png',
                 **kwargs) -> None:
        super().__init__(
            img_suffix=img_suffix, seg_map_suffix=seg_map_suffix, **kwargs)
