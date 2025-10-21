import torch
from pathlib import Path
import numpy as np
import os
from utils.shapenet_utils import snc_category_to_synth_id_all, snc_synth_id_to_category_all, TSDF_VALUE, snc_category_to_synth_id_5, snc_category_to_synth_id_13
import skimage.measure
from utils.sketch_utils import Projection_List, Projection_List_zero
from random import random
from utils.utils import SKETCH_PER_VIEW, SKETCH_NUMBER
from utils.sketch_utils import create_random_pose, get_P_from_transform_matrix
from fnmatch import fnmatch

class occupancy_field_Dataset_folder(torch.utils.data.Dataset):
    def __init__(self, sdf_folder: str, 
                 size: int = 64,
                 data_class : str = "plane"
                 ):
        super().__init__()
        self.sdf_paths = []
        pattern = "*.npy"
        if data_class == "class_2":
            sdf_folders = sdf_folder.split('#')
            for folder in sdf_folders:
                for path, subdirs, files in os.walk(folder):
                    for name in files:
                        if fnmatch(name, pattern):
                            self.sdf_paths.append((path, name))
        else:
            for path, subdirs, files in os.walk(sdf_folder):
                for name in files:
                    if fnmatch(name, pattern):
                        self.sdf_paths.append((path, name))
        
        self.multiplier = 128 // size


    def __len__(self):
        return len(self.sdf_paths)

    def __getitem__(self, index):
        sdf_path = self.sdf_paths[index]
        sdf = np.load(os.path.join(sdf_path[0], sdf_path[1]))
        res = {}
        occupancy_high = np.where(abs(sdf) < TSDF_VALUE, np.ones_like(
            sdf, dtype=np.float32), np.zeros_like(sdf, dtype=np.float32))
        occupancy_low = skimage.measure.block_reduce(
            occupancy_high, (self.multiplier, self.multiplier, self.multiplier), np.max)
        res["occupancy"] = np.expand_dims(2 * occupancy_low - 1, axis=0)

        return res
