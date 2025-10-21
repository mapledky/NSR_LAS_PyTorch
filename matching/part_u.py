import trimesh
import numpy as np
import os
import torch as th
import torch.nn.functional as F
import open3d as o3d
from scipy.spatial import cKDTree

def color_obj_2_ply_colormap(obj_file, color_map, output_file, name='model.ply'):
    mesh = trimesh.load(obj_file, force='mesh')
    vertices = mesh.vertices
    vertices = np.array(vertices)

    os.makedirs(output_file, exist_ok=True) 
    output_file = os.path.join(output_file , name)

    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(vertices)
    point_cloud.colors = o3d.utility.Vector3dVector(color_map)

    o3d.io.write_point_cloud(output_file, point_cloud)
    return True

def get_occupy_voxels(obj_filename, mesh_scale=0.8, resolution=128):
    mesh = trimesh.load(obj_filename, force='mesh')
    vertices = mesh.vertices
    bbmin = vertices.min(0)
    bbmax = vertices.max(0)
    center = (bbmin + bbmax) * 0.5
    scale = 2.0 * mesh_scale / (bbmax - bbmin).max()
    vertex = mesh.vertices
    normalized_vertex = (vertex - center) * scale
    grid_index = ((normalized_vertex + 1) * (resolution - 1) / 2).astype(int)
    grid_index = np.clip(grid_index, 0, resolution - 1)
    return grid_index

def hex_to_rgb(hex_color):
    hex_color = hex_color.lstrip('#')
    return np.array([int(hex_color[i:i+2], 16) / 255.0 for i in (0, 2, 4)])

def create_spatial_colormap(voxels, 
                            start_x='ff0000', end_x='00ffff',   
                            start_y='00ff00', end_y='ff00ff',   
                            start_z='0000ff', end_z='ffff00'):
    """
    根据空间位置，使用 X、Y、Z 三个方向各自的颜色映射，融合为一个 RGB。
    """
    voxels = np.asarray(voxels)
    min_vals = voxels.min(axis=0)
    max_vals = voxels.max(axis=0)
    normed = (voxels - min_vals) / (max_vals - min_vals + 1e-8)

    # 每个轴的渐变色
    color_x = (1 - normed[:, 0, None]) * hex_to_rgb(start_x) + normed[:, 0, None] * hex_to_rgb(end_x)
    color_y = (1 - normed[:, 1, None]) * hex_to_rgb(start_y) + normed[:, 1, None] * hex_to_rgb(end_y)
    color_z = (1 - normed[:, 2, None]) * hex_to_rgb(start_z) + normed[:, 2, None] * hex_to_rgb(end_z)

    # 融合方式：平均
    final_color = (color_x + color_y + color_z) / 3.0

    # 构造 colormap：voxel坐标 → RGB颜色
    colormap = {tuple(voxels[i]): tuple(final_color[i]) for i in range(len(voxels))}
    return colormap

def mapping_occupy_voxels_dict(source_occupy_voxels, target_occupy_voxels, source_coarse_features, target_coarse_features, layer, detail_resolution=128, threshold=float('inf')):
    source_coarse_features = source_coarse_features.squeeze(0)
    coarse_extract_size = 4 * (2 ** layer) 
    coarse_scale = detail_resolution // coarse_extract_size
    source_occupy_down_voxels = np.unique(np.array(source_occupy_voxels // coarse_scale), axis=0)
    target_occupy_down_voxels = np.unique(np.array(target_occupy_voxels // coarse_scale), axis=0)

    source_occupy_coarse_feature = th.stack([source_coarse_features[:,occupy_index[0], occupy_index[1], occupy_index[2]] for occupy_index in source_occupy_down_voxels], dim = 0)

    target_source_voxels_mapping_dict = {}
    for voxel_idx, target_down_voxel in enumerate(target_occupy_down_voxels):
        target_coarse_voxel_features = target_coarse_features[0, :, target_down_voxel[0], target_down_voxel[1], target_down_voxel[2]]
        cos_sim = F.cosine_similarity(source_occupy_coarse_feature, target_coarse_voxel_features.unsqueeze(0), dim=1)
        sorted_indices = th.argsort(cos_sim, descending=True)

        for idx in sorted_indices:
            candidate_source_voxel = source_occupy_down_voxels[idx]
            distance = th.norm(th.tensor(candidate_source_voxel, dtype=th.float32) - th.tensor(target_down_voxel, dtype=th.float32), p=2).item()

            if distance <= threshold: 
                target_source_voxels_mapping_dict[tuple(target_down_voxel)] = candidate_source_voxel
                break
            else:
                max_index = th.argmax(cos_sim)
                target_source_voxels_mapping_dict[tuple(target_down_voxel)] = source_occupy_down_voxels[max_index]
    
    return target_source_voxels_mapping_dict


def get_target_2_source_coarse_based(source_occupy_voxels, target_occupy_voxels, source_coarse_features, target_coarse_features, source_detail_mapping_dict, coarse_scale = 4, detail_scale = 2,expand=0):
    source_coarse_features = source_coarse_features.squeeze(0)

    source_occupy_down_voxels = np.unique(np.array(source_occupy_voxels // detail_scale), axis=0)
    target_occupy_down_voxels = np.unique(np.array(target_occupy_voxels // detail_scale), axis=0)
    source_occupy_down_feature = th.stack([source_coarse_features[:,occupy_index[0], occupy_index[1], occupy_index[2]] for occupy_index in source_occupy_down_voxels], dim = 0)
    target_source_voxels_mapping_dict = {}

    for voxel_idx, target_down_voxel in enumerate(target_occupy_down_voxels):
        target_occupy_down_voxel_feature = target_coarse_features[0, :, target_down_voxel[0], target_down_voxel[1], target_down_voxel[2]]
        source_voxel_index_pick = get_index_of_choosing_expand_voxels(target_down_voxel, source_occupy_down_voxels,  source_detail_mapping_dict, coarse_scale//detail_scale, expand)
        source_occupy_down_feature_pick = source_occupy_down_feature[source_voxel_index_pick]

        cos_sim = F.cosine_similarity(source_occupy_down_feature_pick, target_occupy_down_voxel_feature.unsqueeze(0), dim=1)
        max_index = th.argmax(cos_sim)

        target_source_voxels_mapping_dict[tuple(target_down_voxel)] = source_occupy_down_voxels[source_voxel_index_pick[max_index]]
    return target_source_voxels_mapping_dict

def get_index_of_choosing_expand_voxels(target_detail_voxel, source_detail_occupy_voxels, target_source_mapping_dict,scale = 2, expand = 1):
    target_coarse_voxels = list(target_source_mapping_dict.keys())
    target_coarse_tree = cKDTree(target_coarse_voxels)
    target_detail_voxel_down = target_detail_voxel // scale
    target_coarse_index = target_coarse_tree.query_ball_point(target_detail_voxel_down, r=expand)
    target_coarse_voxel_set = [target_coarse_voxels[i] for i in target_coarse_index]
    source_coarse_voxel_set = np.array([target_source_mapping_dict.get(tuple(target_coarse_pick)) for target_coarse_pick in target_coarse_voxel_set])
    source_detail_pick_index = []
    for idx, source_detail_voxel in enumerate(source_detail_occupy_voxels):
        source_detail_voxel_down = np.array(source_detail_voxel // scale)
        if np.any(np.all(source_coarse_voxel_set == source_detail_voxel_down, axis=1)):
            source_detail_pick_index.append(idx)
    return np.array(source_detail_pick_index)
