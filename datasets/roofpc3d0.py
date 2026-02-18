import os
import sys

import numpy as np
import torch
import utils.pc_util as pc_util
from torch.utils.data import Dataset
from utils.pc_util import scale_points, shift_scale_points



DATASET_ROOT_DIR = "roofpc3d/scans" #"scannet/scans"  ## Replace with path to dataset
DATASET_ROOT_DIR_ = "roofpc3d/scans_test"
DATASET_METADATA_DIR = "roofpc3d/meta_data" ## Replace with path to dataset

class Roofpc3dDatasetConfig(object):
    def __init__(self):
        self.num_semcls = 1
        self.num_angle_bin = 12
        self.max_num_obj = 12
        self.max_num_rg_center = 30



class Roofpc3dDetectionDataset(Dataset):
    def __init__(
        self,
        dataset_config,
        split_set="train",
        root_dir=None,
        meta_data_dir=None,
        num_points=2048,
        use_normal=False,
        use_semcls=False,
        mask_pred=False,
        augment=False,
        use_random_cuboid=True,
        random_cuboid_min_points=30000,
    ):

        self.dataset_config = dataset_config
        assert split_set in ["train", "val"]
        if root_dir is None:
            if split_set == "train":
                root_dir = DATASET_ROOT_DIR
            else:
                root_dir = DATASET_ROOT_DIR_

        if meta_data_dir is None:
            meta_data_dir = DATASET_METADATA_DIR

        self.data_path = root_dir
        all_scan_names = list(
            set(
                [
                    os.path.basename(x)[0:6]
                    for x in os.listdir(self.data_path)
                    if x.endswith(".txt")
                ]
            )
        )
        if split_set == "all":
            self.scan_names = all_scan_names
        elif split_set in ["train", "val", "test"]:
            split_filenames = os.path.join(meta_data_dir, f"roofpc3d_{split_set}.txt")
            with open(split_filenames, "r") as f:
                self.scan_names = f.read().splitlines()
            # remove unavailiable scans
            num_scans = len(self.scan_names)
            self.scan_names = [
                sname for sname in self.scan_names if sname in all_scan_names
            ]
            print(f"kept {len(self.scan_names)} scans out of {num_scans}")
        else:
            raise ValueError(f"Unknown split name {split_set}")

        self.num_points = num_points
        self.use_normal = use_normal
        self.use_semcls = use_semcls
        self.mask_pred = mask_pred

        self.center_normalizing_range = [
            np.zeros((1, 3), dtype=np.float32),
            np.ones((1, 3), dtype=np.float32),
        ]

    def __len__(self):
        return len(self.scan_names)
    

    def centroid_normalization(self, point_cloud, plane_center, rg_center):
        #calculate mean center point
        centroid = np.mean(point_cloud, axis=0)
        point_offset = point_cloud - centroid
        pl_center_offset = plane_center - centroid #；‘m'l'n
        rg_center_offset = rg_center - centroid

        #calculate max distance from centroid
        max_dist = np.max(np.sqrt(np.sum(point_offset ** 2, axis=1)))

        #normalization
        point_norm = point_offset / max_dist
        pl_center_norm = pl_center_offset / max_dist
        rg_center_norm = rg_center_offset / max_dist
        
        return point_norm, pl_center_norm, rg_center_norm


    def __getitem__(self, idx):
        scan_name = self.scan_names[idx]
        #mesh_vertices = np.loadtxt(os.path.join(self.data_path, scan_name) + "_norm.txt")
        mesh_vertices = np.loadtxt(os.path.join(self.data_path, scan_name) + ".txt")

        instance_planes = np.loadtxt(os.path.join(self.data_path, scan_name) + "_planes.txt")
        instance_rg_centers = np.loadtxt(os.path.join(self.data_path, scan_name) + "_ct.txt")
        if len(instance_rg_centers) > self.dataset_config.max_num_rg_center:
            instance_rg_centers = instance_rg_centers[0:self.dataset_config.max_num_rg_center, :]

        if not self.use_normal:
            point_cloud = mesh_vertices[:, :]  # do not use color for now
            #pcl_normal = mesh_vertices[:, 3:6]
        else:
            point_cloud = mesh_vertices[:, :]
            #point_cloud[:, 3:] = mesh_vertices[:, 4:7]
            #pcl_normal = point_cloud[:, 3:6]

        if self.use_semcls:
          #  floor_height = np.percentile(point_cloud[:, 2], 0.99)
          ##  height = point_cloud[:, 2]  floor_height-
            point_cloud = point_cloud[:, :]
            #pcl_normal = point_cloud[:, 3:6]

        # ------------------------------- LABELS ------------------------------
        MAX_NUM_OBJ = self.dataset_config.max_num_obj
        MAX_NUM_RG = self.dataset_config.max_num_rg_center
        target_planes_center= np.zeros((MAX_NUM_OBJ, 3), dtype=np.float32)
        #target_planes_normal= np.zeros((MAX_NUM_OBJ, 3), dtype=np.float32)
        target_planes_mask = np.zeros((MAX_NUM_OBJ), dtype=np.float32)

        target_rg_center= np.zeros((MAX_NUM_RG, 7), dtype=np.float32)
        target_rg_mask= np.zeros((MAX_NUM_RG), dtype=np.float32)

        target_mask = np.zeros((MAX_NUM_OBJ, len(point_cloud)), dtype=np.float32)

        plane_id = np.unique(point_cloud[:, 3])
        for i, id in enumerate(plane_id):
            indice = point_cloud[:, 3]==id
            if self.mask_pred:
                center = np.mean(point_cloud[indice, :3], axis=0)
                instance_planes[i, :3] = center[:3]
                instance_planes[i, -1] = id
            target_mask[i, indice] = 1.0



        '''
        for i in range(instance_planes.shape[0]):
            planes = instance_planes[i]
            angle_tgt_1[i] = planes[3]
            angle_tgt_2[i] = planes[4]
        '''
   

        #angle_tgt_1 = angle_tgt_1.astype(np.float32)
        #angle_tgt_2 = angle_tgt_2.astype(np.float32)
        

        target_planes_mask[0 : instance_planes.shape[0]] = 1
        target_planes_center[0 : instance_planes.shape[0], :] = instance_planes[:, 0:3]
        target_rg_mask[0 : instance_rg_centers.shape[0]] = 1
        target_rg_center[0 : instance_rg_centers.shape[0], :] = instance_rg_centers[:, 0:7]
        #target_planes_normal[0 : instance_planes.shape[0], :] = instance_planes[:, 3:6]


        pc_points = point_cloud[:, :3]
        pl_centers = target_planes_center.astype(np.float32)[:, :3]
        rg_centers = target_rg_center.astype(np.float32)[:, :3]
        

        ( 
            point_cloud_normalized, 
            planes_centers_normalized,
            rg_centers_normalized, 
        ) = self.centroid_normalization(pc_points, pl_centers, rg_centers)
        


        #raw_sizes = target_planes[:, 3:6]
        point_cloud_dims_min = point_cloud_normalized.min(axis=0)[:3]
        point_cloud_dims_max = point_cloud_normalized.max(axis=0)[:3]

        point_cloud_normalized = np.concatenate((point_cloud_normalized, point_cloud[:, -1, None]), axis=1)
        
        planes_centers_normalized = planes_centers_normalized * target_planes_mask[..., None]
        target_rg_center[:, :3] = rg_centers_normalized[:, :3]
        rg_centers_normalized = target_rg_center


        '''
        #cube normalization
        pc = point_cloud[:, :3]
        point_cloud_normalized = shift_scale_points(
            pc[None, ...],
            src_range=[
                point_cloud_dims_min[None, ...],
                point_cloud_dims_max[None, ...],
            ],
            dst_range=self.center_normalizing_range,
        )
        point_cloud_normalized = point_cloud_normalized.squeeze(0)
        point_cloud_normalized = np.concatenate((point_cloud_normalized, point_cloud[:, 3:8], point_cloud[:, -1, None]), axis=1)
 
        
        planes_centers = target_planes_center.astype(np.float32)[:, :3]
        planes_centers_normalized = shift_scale_points(
            planes_centers[None, ...],
            src_range=[
                point_cloud_dims_min[None, ...],
                point_cloud_dims_max[None, ...],
            ],
            dst_range=self.center_normalizing_range,
        )
        planes_centers_normalized = planes_centers_normalized.squeeze(0)
        planes_centers_normalized = planes_centers_normalized * target_planes_mask[..., None]
        '''
        

        ret_dict = {}
        ret_dict["scan_name"] = scan_name
        ret_dict["point_clouds"] = point_cloud.astype(np.float32)
        ret_dict["point_clouds_normalized"] = point_cloud_normalized.astype(np.float32)

        ret_dict["gt_plane_center"] = target_planes_center.astype(np.float32)
        ret_dict["gt_plane_center_normalized"] =  planes_centers_normalized.astype(
            np.float32
        )
        ret_dict["rg_center_normalized"] = rg_centers_normalized.astype(np.float32)
        ret_dict["rg_center_present"] = target_rg_mask.astype(np.float32)

        '''
        ret_dict["gt_plane_normal_normalized"] =  target_planes_normal.astype(
            np.float32
        )
        '''
        #ret_dict["gt_angle_class_label"] = angle_classes.astype(np.int64)
        #ret_dict["gt_angle_residual_label"] = angle_residuals.astype(np.float32)

        target_centers_semcls = np.zeros((MAX_NUM_OBJ))
        target_centers_semcls[0 : instance_planes.shape[0]] = instance_planes[:, -1] #0-9, 9:no_plane
        target_planes_semcls = np.zeros((MAX_NUM_OBJ))
        target_planes_semcls[0 : instance_planes.shape[0]] = instance_planes[:, 3] #0.0

        
        ret_dict["gt_plane_sem_cls_label"] = target_planes_semcls.astype(np.int64)
        ret_dict["gt_center_sem_cls_label"] = target_centers_semcls.astype(np.int64)

        ret_dict["gt_plane_present"] = target_planes_mask.astype(np.float32)

        ret_dict["mask_tgt"] = target_mask.astype(np.float32)
        
        #ret_dict["pcl_normal"] = pcl_normal.astype(np.float32)
        #ret_dict["angle_tgt_1"] = angle_tgt_1.astype(np.float32)
        #ret_dict["angle_tgt_2"] = angle_tgt_2.astype(np.float32)


        ret_dict["point_cloud_dims_min"] = point_cloud_dims_min.astype(np.float32)
        ret_dict["point_cloud_dims_max"] = point_cloud_dims_max.astype(np.float32)
        return ret_dict
