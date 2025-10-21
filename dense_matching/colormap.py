import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import numpy as np
import torch as th

from network.model_trainer import DiffusionModel
from utils.shapenet_utils import TSDF_VALUE
import skimage.measure
from datetime import datetime

from matching.part_u import color_obj_2_ply_colormap
from matching.part_u import get_occupy_voxels
from matching.part_u import create_spatial_colormap
import json


test_file = 'dense_matching/test_file.json'
test_id = 0

with open(test_file, 'r') as f:
    test_params = json.load(f)[test_id]

source_id = test_params.get('source_id')
category = test_params.get('category')
model_tag = test_params.get('model_tag')
coarse_extract_timestep = test_params.get('coarse_extract_timestep')
extract_layer_multi = test_params.get('coarse_extract_layer_multi')

match_expand = test_params.get('expand')

source_root_path = 'dataset/ShapeNet/' + category
target_root_path = 'dataset/ShapeNet/' + category
output_root_path = 'outputs/dense/' + category

test_file_path = 'dataset/TestFile/' + category  +'/' + source_id + '.txt'

current_time = datetime.now()
formatted_time = current_time.strftime("%m-%d-%H-%M")

output_root_path = os.path.join(output_root_path, source_id, str(extract_layer_multi) + '_' +formatted_time)

coarse_resolution = 64
detail_resolution = 128

scale_arr = [detail_resolution // (4 * (2 ** layer_n)) for layer_n in extract_layer_multi]
multiplier = detail_resolution // coarse_resolution

coarse_total_steps = 50

coarse_model_path = './results/' + model_tag + '/epoch=3999.ckpt'
coarse_model_name, coarse_model_id = coarse_model_path.split('/')[-2], coarse_model_path.split('/')[-1]
coarse_discrete_diffusion = DiffusionModel.load_from_checkpoint(coarse_model_path).cuda()

def get_input(sdf_path):
    sdf_npy = np.load(sdf_path)
    thereshold = TSDF_VALUE * np.ones_like(sdf_npy)
    occupancy_high = np.where(abs(sdf_npy) < thereshold, np.ones_like(
        sdf_npy, dtype=np.float32), np.zeros_like(sdf_npy, dtype=np.float32))
    occupancy_low = skimage.measure.block_reduce(
        occupancy_high, (multiplier, multiplier, multiplier), np.max)
    occupancy_low = th.from_numpy(np.expand_dims(2 * occupancy_low - 1, axis=0)).unsqueeze(0).cuda()
    return occupancy_low

def detach_gpu(data):
    if isinstance(data, th.Tensor) and data.is_cuda:
        return data.detach().cpu()
    elif isinstance(data, list):
        return [detach_gpu(item) for item in data]
    else:
        return data
def get_coarse_features(occupancy_low):
    coarse_generator = coarse_discrete_diffusion.ema_model
    coarse_features = coarse_generator.sample_unconditional_single_t(
            batch_size=1, steps=coarse_total_steps, extract_step=coarse_extract_timestep, extract_l = extract_layer_multi, img = occupancy_low)
    coarse_features = detach_gpu(coarse_features)
    th.cuda.empty_cache()
    return coarse_features

source_file = os.path.join(source_root_path, source_id)
source_sdf_file = os.path.join(source_file, 'model.npy')##sdf-process of water-proof obj file
source_obj_file = os.path.join(source_file, 'model.fixed.obj')#water-proof processed obj

source_occupy_sdf = get_occupy_voxels(source_obj_file, resolution= detail_resolution) 
source_occupy_sdf_detail = source_occupy_sdf // (scale_arr[-1])
source_occupy_sdf_detail_unique = np.unique(source_occupy_sdf_detail, axis = 0)


source_occupy_colormap_dict = create_spatial_colormap(source_occupy_sdf_detail_unique)
source_occupancy_low = get_input(source_sdf_file)

color_obj_2_ply_colormap(source_obj_file, source_occupy_sdf // scale_arr[-1], source_occupy_colormap_dict, os.path.join(output_root_path, 'source'))
source_coarse_features = get_coarse_features(source_occupancy_low)

#load target
test_target_path = np.loadtxt(test_file_path, dtype=str)
num_target = len(test_target_path)
print('num_target '+ str(num_target))
target_path_arr = [os.path.join(target_root_path, d) for d in test_target_path]

target_output_arr = [os.path.join(output_root_path, d) for d in test_target_path]
sdf_target_path_arr = [os.path.join(d, 'model.npy') for d in target_path_arr]
obj_target_path_arr = [os.path.join(d, 'model.fixed.obj') for d in target_path_arr]

from matching.part_u import mapping_occupy_voxels_dict, get_target_2_source_coarse_based
test_num = len(target_path_arr)
print('total_num ' , test_num)

for i in range(len(target_path_arr)):  
    sdf_target_path = sdf_target_path_arr[i]
    obj_target_path = obj_target_path_arr[i]
    target_output_path= target_output_arr[i]
    if os.path.exists(target_output_path):
        continue
    print("process:", str(i))
    target_occupancy_low = get_input(sdf_target_path)
    target_coarse_features = get_coarse_features(target_occupancy_low)
    target_occupy_voxel = get_occupy_voxels(obj_target_path, resolution=detail_resolution)
    
    target_source_coarse_mapping = mapping_occupy_voxels_dict(source_occupy_sdf, target_occupy_voxel, source_coarse_features[0], target_coarse_features[0], extract_layer_multi[0], detail_resolution=detail_resolution)

    for layer_idx, layer_n in enumerate(extract_layer_multi):
        if layer_idx == 0:continue
        target_source_coarse_mapping = get_target_2_source_coarse_based(source_occupy_sdf, target_occupy_voxel, source_coarse_features[layer_idx], target_coarse_features[layer_idx], target_source_coarse_mapping, coarse_scale=scale_arr[layer_idx-1], detail_scale=scale_arr[layer_idx], expand=match_expand)
    
    target_occupy_colormap_dict = {}
    for target_voxel in target_source_coarse_mapping.keys():
        source_map_voxel = target_source_coarse_mapping.get(target_voxel)
        target_occupy_colormap_dict[target_voxel] = source_occupy_colormap_dict.get(tuple(source_map_voxel))
    color_obj_2_ply_colormap(obj_target_path, target_occupy_voxel // scale_arr[-1], target_occupy_colormap_dict, target_output_path)
    if i ==test_num : break