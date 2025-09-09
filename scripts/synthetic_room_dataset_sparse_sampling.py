# sparse_sampling_v2.py， Mesh bounding box sampling, 来提速
import os
from glob import glob
import open3d.core as o3c
import numpy as np
import trimesh
from tqdm import tqdm
import torch
import time
from kaolin.ops.mesh import check_sign, face_areas, sample_points
import kaolin as kal

capacity = 1000
device = 'cuda:0'
o3c_device = o3c.Device("cpu:0")

def mesh_contains(mesh_list, points):
    """
    :param mesh_list: list of trimesh.Trimesh objects
    :param points: Nx3 numpy array of points
    :return: boolean array of shape (N,) indicating whether each point is inside any mesh
    """
    assert points.ndim == 2, "Points should be a Nx3 numpy array"
    contains = torch.zeros(points.shape[0], dtype=torch.bool, device=device)
    
    classes = -2 * torch.ones(points.shape[0], dtype=torch.long, device=device) # -2 means not in any class
    for class_id, mesh in mesh_list:      
        single_containes = check_sign(mesh.vertices, mesh.faces, points[None, :]).squeeze(0)
        contains |= single_containes
        
        classes[single_containes] = int(class_id)
            
    contains_np = contains.cpu().numpy()
    classes_np = classes.cpu().numpy()
    return contains_np, classes_np

def block_uniform_sampling(block_idx, block_size, block_resolution, bounds, mesh_list, classes_list):
    block_min = block_idx * block_size + np.array([bounds[0], bounds[1], bounds[2]])
    
    x_coords = np.linspace(block_min[0], block_min[0] + block_size, block_resolution, endpoint=False)
    y_coords = np.linspace(block_min[1], block_min[1] + block_size, block_resolution, endpoint=False)
    z_coords = np.linspace(block_min[2], block_min[2] + block_size, block_resolution, endpoint=False)
    x_coords, y_coords, z_coords = np.meshgrid(x_coords, y_coords, z_coords, indexing='ij')
    sample_points = np.stack([x_coords, y_coords, z_coords], axis=-1).reshape(-1, 3) # N*3
    occ, classes = mesh_contains(mesh_list, torch.from_numpy(sample_points).float().to(device), classes_list) # N
    occ = occ.reshape(block_resolution, block_resolution, block_resolution)
    classes = classes.reshape(block_resolution, block_resolution, block_resolution)
    return occ, classes

def batch_block_uniform_sampling(mesh_block_dict, block_size, block_resolution, bounds):
    occ_batch = []
    classes_batch = []
    block_idx_batch = []
    for meshes, block_idx_list in mesh_block_dict.items():
        batch_sample_points = []
        for block_idx in block_idx_list:
            block_idx = np.array(block_idx)  # convert to numpy array
            block_idx_batch.append(block_idx)
            block_min = block_idx * block_size + np.array([bounds[0], bounds[1], bounds[2]])
            # block_min = block_idx * block_size
            x_coords = np.linspace(block_min[0], block_min[0] + block_size, block_resolution, endpoint=False)
            y_coords = np.linspace(block_min[1], block_min[1] + block_size, block_resolution, endpoint=False)
            z_coords = np.linspace(block_min[2], block_min[2] + block_size, block_resolution, endpoint=False)
            x_coords, y_coords, z_coords = np.meshgrid(x_coords, y_coords, z_coords, indexing='ij')
            sample_points = np.stack([x_coords, y_coords, z_coords], axis=-1).reshape(-1, 3) # N, 3
            batch_sample_points.append(sample_points)
        batch_sample_points = np.vstack(batch_sample_points)  # B*N, 3
        occ, classes = mesh_contains(meshes, torch.from_numpy(batch_sample_points).float().to(device)) # B*N
        occ = occ.reshape(len(block_idx_list), block_resolution, block_resolution, block_resolution)
        classes = classes.reshape(len(block_idx_list), block_resolution, block_resolution, block_resolution)
        occ_batch.append(occ)
        classes_batch.append(classes)
    
    occ_batch = np.concatenate(occ_batch, axis=0) # B, R, R, R
    classes_batch = np.concatenate(classes_batch, axis=0)  # B, R,
    return occ_batch, classes_batch, block_idx_batch


def surface_sampling(mesh_list, n_surface_points=500000):
    areas = np.array([face_areas(mesh.vertices, mesh.faces).sum().cpu().numpy() for mesh in mesh_list])
    areas /= sum(areas)
    n_points = [int(c * n_surface_points) for c in areas]
    points = []
    for i, mesh in enumerate(mesh_list):
        surface_points, _ = sample_points(mesh.vertices, mesh.faces, n_points[i])  
        points.append(surface_points[0].cpu().numpy())
    points = np.concatenate(points, axis=0)
    return points

def get_block_mesh_dict(mesh_list, classes_list, block_size, bounds, sampling_inside):
    block_indices_min = np.array([0, 0, 0]).astype(int)
    block_indices_max = np.ceil(np.array([bounds[3]-bounds[0], bounds[4]-bounds[1], bounds[5]-bounds[2]]) / block_size).astype(int)
    
    block_mesh_dict = {}
    for mesh, class_id in zip(mesh_list, classes_list):
        # get the block index touched by the mesh
        
        # step 1: get the bounding box of the mesh
        if sampling_inside:
            min_coords = mesh.vertices.min(dim=1).values.cpu().numpy()[0] - np.array([bounds[0], bounds[1], bounds[2]])  # 1xNx3 -> 3 (min_x, min_y, min_z)
            max_coords  = mesh.vertices.max(dim=1).values.cpu().numpy()[0] - - np.array([bounds[0], bounds[1], bounds[2]])  # 1xNx3 -> 3 (max_x, max_y, max_z)
            # 
            start_block_idx = np.floor(min_coords / block_size).astype(int)
            end_block_idx = np.ceil(max_coords / block_size).astype(int)
            x_coords = np.arange(start_block_idx[0], end_block_idx[0])
            y_coords = np.arange(start_block_idx[1], end_block_idx[1])
            z_coords = np.arange(start_block_idx[2], end_block_idx[2])
            x_coords, y_coords, z_coords = np.meshgrid(x_coords, y_coords, z_coords, indexing='ij')
            block_indices = np.stack([x_coords, y_coords, z_coords], axis=-1).reshape(-1, 3)

            block_centers = block_indices * block_size + np.array([bounds[0], bounds[1], bounds[2]]) + block_size / 2
            # block_centers = block_indices * block_size + block_size / 2
            block_indices_mask, _ = mesh_contains([(class_id, mesh)], torch.from_numpy(block_centers).float().to(device=device))
            valid_block_indices = block_indices[block_indices_mask]
        
        # step 2: surface sampling
        # if int(class_id) in [0, 1, 2, 10, 23, 25]:
        #     n_sampling_points = 500000  # ground, 采样点数
        # else:
        #     n_sampling_points = 100000
        n_sampling_points = 100000
        surface_sampling_points = surface_sampling([mesh], n_surface_points=n_sampling_points)  # sample surface points to ensure the mesh is valid
        surface_block_indices = np.floor( (surface_sampling_points - np.array([bounds[0], bounds[1], bounds[2]])) / block_size).astype(int)
        # surface_block_indices = np.floor( surface_sampling_points / block_size).astype(int)
        surface_block_indices = np.unique(surface_block_indices, axis=0)
        
        if sampling_inside:
            all_block_indices = np.unique(np.concatenate([valid_block_indices, surface_block_indices], axis=0), axis=0)
        else:
            all_block_indices = surface_block_indices
        
        # limit sampling to the bounds
        block_indices_mask = np.all((all_block_indices >= block_indices_min) & (all_block_indices < block_indices_max), axis=1)
        all_block_indices = all_block_indices[block_indices_mask]
        
        for block_idx in all_block_indices:
            block_key = tuple(block_idx)
            if block_key not in block_mesh_dict:
                block_mesh_dict[block_key] = set()
            block_mesh_dict[block_key].add((class_id, mesh))
    return block_mesh_dict    

def batch_block_mesh_dict(block_mesh_dict):
    # if one block_index touch the same mesh, we merge them
    batch_dict = {}
    for block_indice, meshes in block_mesh_dict.items(): 
        meshes = tuple(sorted(meshes, key=lambda x: x[0]))  # sort by class_id
        if meshes not in batch_dict:
            batch_dict[meshes] = []
        batch_dict[meshes].append(block_indice)
    return batch_dict

def sparse_sampling(bounds, mesh_list, classes_list, voxel_size, block_resolution, sampling_inside):
    """
    :param bounds: [xmin, ymin, zmin, xmax, ymax, zmax] , min and max bound
    :param mesh_list: list of trimesh.Trimesh objects
    :param voxel_size: float, size of each voxel
    :param block_resolution: int, resolution of each voxel block
    :return: hashmap, key: voxel index, value: sampled points in the voxel
    """
    block_size = voxel_size * block_resolution
    
    block_mesh_dict = get_block_mesh_dict(mesh_list, classes_list, block_size, bounds, sampling_inside) # 记录一个 block 占据哪几个mesh
    mesh_block_dict = batch_block_mesh_dict(block_mesh_dict)  # 合并同一个 block 的 mesh
    

    hashmap = o3c.HashMap(50000,
                        key_dtype=o3c.int64,
                        key_element_shape=(3),
                        value_dtypes=(o3c.bool, o3c.int8),  # 多个元素加s 
                        value_element_shapes=((block_resolution, block_resolution, block_resolution), (block_resolution, block_resolution, block_resolution)),  # 每个格子4096， 对应cuda线程256*16
                        device=o3c_device)
    
    occ, classes, block_indices = batch_block_uniform_sampling(mesh_block_dict, block_size, block_resolution, bounds)
    
    classes = classes.astype(np.int8)
    hashmap.insert(o3c.Tensor(block_indices, device=o3c_device), (o3c.Tensor(occ, device=o3c_device), o3c.Tensor(classes, device=o3c_device)))
    
    return hashmap

def merge_meshes(mesh_list):
    out_mesh = mesh_list[0]
    for mesh in mesh_list[1:]:
        n_vertices = out_mesh.vertices.shape[0]
        v = mesh.vertices
        f = mesh.faces + n_vertices
        n = mesh.face_normals
        out_mesh = trimesh.Trimesh(
            vertices = np.concatenate([out_mesh.vertices, v]),
            faces = np.concatenate([out_mesh.faces, f]),
            face_normals=np.concatenate([out_mesh.face_normals, n]),
            process=False
        )
    return out_mesh

input_path = '/hd_cache/datasets/synthetic_room_dataset_with_meshes'
output_path = '/hd_cache/datasets/synthetic_room_dataset_with_meshes'
n_objects = [8, 7, 6, 5, 4] 

for n in n_objects:
    room_path = f'{input_path}/rooms_{n:02d}'
    file_list = glob(f'{room_path}/*.glb')
    for file_path in tqdm(file_list):
        file_name = os.path.basename(file_path).split('.')[0]
        mesh = trimesh.load(file_path, force='mesh')
        scale = 1.0
        # for normalized geometry scene
        scene = trimesh.load(file_path, process=False, force='scene')
        meshes = []
        classes = []
        for node_name in scene.graph.nodes_geometry:
            class_idx = node_name.split('_')[-1]
            classes.append(class_idx)
            geom_name = scene.graph[node_name][1]
            geometry = scene.geometry[geom_name]
            transform = scene.graph[node_name][0]
            if isinstance(geometry, trimesh.Trimesh):
                geometry.apply_transform(transform)
                vertices = scale * torch.from_numpy(geometry.vertices).float().to(device)
                faces = torch.from_numpy(geometry.faces).long().cuda().to(device)
                kaolin_mesh = kal.rep.SurfaceMesh(vertices, faces).to_batched()
                meshes.append(kaolin_mesh)


        # bound index必须从 0 开始
        # start_time = time.time()
        vocel_block = sparse_sampling(bounds=[-0.5, -0.5, -0.5, 0.5, 0.5, 0.5],
                                    mesh_list=meshes,
                                    classes_list=classes,
                                    voxel_size=1/512,    # 64 block, 64*16
                                    block_resolution=16,
                                    sampling_inside=False)  
        # print("--- %s seconds ---" % (time.time() - start_time))
        vocel_block.save(f'{output_path}/rooms_{n:02d}/{file_name}_voxel_512_res_16_wo_inside')

# time: voxel_size=1/2000,  block_resolution=16, 115s
# time: voxel_size=1/2000,  block_resolution=8, 108s
# time: voxel_size=1/1000,  block_resolution=16, 22s
# time: voxel_size=1/1000,  block_resolution=8, 21s

# update vierion
# time: voxel_size=1/1000,  block_resolution=16, 1.7s
