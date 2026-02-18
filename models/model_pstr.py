# Copyright (c) Facebook, Inc. and its affiliates.
import os
import math
from functools import partial
import time

import numpy as np
import torch
import torch.nn as nn

from utils.pc_util import scale_points, shift_scale_points

from models.basic_class import GenericMLP
from models.position_embedding import PositionEmbeddingCoordsSine
from models.transformer import (TransformerEncoder, TransformerDecoder,
                                TransformerDecoderLayer, TransformerEncoderLayer)
                                

from models.pointnet2 import *

def furthest_point_sample(xyz, npoint):
    """
    Input:
        xyz: pointcloud data, [B, N, C]
        npoint: number of samples
    Return:
        centroids: sampled pointcloud index, [B, npoint]
    """
    device = xyz.device
    B, N, C = xyz.shape
    centroids = torch.zeros(B, npoint, dtype=torch.long).to(device)
    distance = torch.ones(B, N).to(device) * 1e10
    farthest = torch.randint(0, N, (B,), dtype=torch.long).to(device)
    batch_indices = torch.arange(B, dtype=torch.long).to(device)
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].view(B, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, -1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, -1)[1]

    return centroids



class PlaneProcessor(object):
    """
    Class to convert 3DETR MLP head outputs into bounding planes
    """

    def __init__(self, dataset_config):
        self.dataset_config = dataset_config

    def compute_objectness_and_cls_prob(self, cls_logits):
        '''
        assert cls_logits.shape[-1] == self.dataset_config.num_semcls + 1
        cls_prob = torch.nn.functional.softmax(cls_logits, dim=-1)
        objectness_prob = 1 - cls_prob[..., -1]
        return cls_prob[..., :-1], objectness_prob
        '''
        
        assert cls_logits.shape[-1] == self.dataset_config.num_semcls
        cls_prob = torch.nn.functional.sigmoid(cls_logits)   
        objectness_prob = cls_prob[..., :] 
        return cls_prob[..., :], objectness_prob
        
    
   

class Model_RoofSeg(nn.Module):
    """
    Main RoofSeg model. Consists of the following learnable sub-models
    - Pointnet2_SA_MSG: takes raw point cloud, subsamples it and projects into "D" dimensions
                Input is a Nx3 matrix of N point coordinates
                Output is a N'xD matrix of N' point features
    - encoder: series of self-attention blocks to extract point features
                Input is a N'xD matrix of N' point features
                Output is a N'x D matrix of N' point features.

    - Pointnet2_FP: Input is a N'xD matrix of N' point features
                Output is a N x D_out matrix of N point features.

    - query computation: samples a set of B coordinates from the N' points
                and outputs a BxD matrix of query features.
    - decoder: series of self-attention and cross-attention blocks to produce BxD plane features
                Takes N'xD features from the encoder and BxD query features.
    - mlp_heads: Predicts possible plane parameters and classes from the BxD plane features
    """

    def __init__(
        self,
        encoder,
        decoder,
        dataset_config,
        encoder_layer_num,
        decoder_layer_num,
        decoder_num,
        share_decoder,
        encoder_dim=256, #512+512
        decoder_dim=256,
        position_embedding="fourier", 
        in_channel=3,
        mlp_dropout=0.3,
        num_queries=64,
        use_normal = False,
        query_with_normal = False,
        use_center_proposal = False,
        mask_pred = False,
        not_use_encoder = False,
        edge_pred = False,
        outlier_pred = False,
        boundary_aware_mask = False,
        norm_fn_name = "bn1d",

    ):
        super().__init__()
        
        self.num_queries = num_queries
        self.use_normal = use_normal
        self.query_with_normal = query_with_normal
        self.use_center_proposal = use_center_proposal
        self.mask_pred = mask_pred
        self.not_use_encoder = not_use_encoder
        self.encoder_layer_num = encoder_layer_num
        self.decoder_layer_num = decoder_layer_num
        self.decoder_num = decoder_num
        self.share_decoder = share_decoder
        self.edge_pred = edge_pred
        self.outlier_pred = outlier_pred
        self.boundary_aware_mask = boundary_aware_mask
        self.norm_fn_name = norm_fn_name

        self.curr_epoch = 0
        self.is_training = False
        
        self.sa1 = PointNetSetAbstractionMsg(1024, [0.05, 0.1], [16, 32], in_channel,[[16, 16, 32], [32, 32, 64]], norm_fn_name)
        self.sa2 = PointNetSetAbstractionMsg(256, [0.1, 0.2], [16, 32], 32+64, [[64, 64, 128], [64, 64, 128]], norm_fn_name)
        self.sa3 = PointNetSetAbstractionMsg(64, [0.2, 0.4], [16, 32], 128+128, [[128, 196, 256],[128, 196, 256]], norm_fn_name)
        self.sa4 = PointNetSetAbstractionMsg(16, [0.4, 0.8], [16, 32], 256+256, [[256, 256, 512], [256, 256, 512]], norm_fn_name)
        
        self.encoder = nn.ModuleList()
        for i in range(encoder_layer_num):
            self.encoder.append(encoder)

        self.fp4 = PointNetFeaturePropagation(512+512 + 256+256, [256, 256], norm_fn_name)
        self.fp3 = PointNetFeaturePropagation(128+128 + 256, [256, 256], norm_fn_name)
        self.fp2 = PointNetFeaturePropagation(32+64 + 256, [256, 128], norm_fn_name)
        self.fp1 = PointNetFeaturePropagation(128, [128, 128, 128], norm_fn_name)

        self.conv4 = nn.Conv1d(256, 128, 1)
        self.conv4_ = nn.Conv1d(128, 256, 1)
        if norm_fn_name == "bn1d":
            self.bn4 = nn.BatchNorm1d(128)
            self.bn4_ = nn.BatchNorm1d(256)
        elif norm_fn_name == "In":
            self.bn4 = nn.InstanceNorm1d(128)
            self.bn4_ = nn.InstanceNorm1d(256)
        elif norm_fn_name == "gn":
            self.bn4 = nn.GroupNorm(32, 128)
            self.bn4_ = nn.GroupNorm(32, 256)
        
        
        self.conv3 = nn.Conv1d(256, 128, 1)
        self.conv3_ = nn.Conv1d(128, 256, 1)
        if norm_fn_name == "bn1d":
            self.bn3 = nn.BatchNorm1d(128)
            self.bn3_ = nn.BatchNorm1d(256)
        elif norm_fn_name == "In":
            self.bn3 = nn.InstanceNorm1d(128)
            self.bn3_ = nn.InstanceNorm1d(256)
        elif norm_fn_name == "gn":
            self.bn3 = nn.GroupNorm(32, 128)
            self.bn3_ = nn.GroupNorm(32, 256)

        self.conv2 = nn.Conv1d(128, 128, 1)
        self.conv2_ = nn.Conv1d(128, 128, 1)
        if norm_fn_name == "bn1d":
            self.bn2 = nn.BatchNorm1d(128)
            self.bn2_ = nn.BatchNorm1d(128)
        elif norm_fn_name == "In":
            self.bn2 = nn.InstanceNorm1d(128)
            self.bn2_ = nn.InstanceNorm1d(128)
        elif norm_fn_name == "gn":
            self.bn2 = nn.GroupNorm(32, 128)
            self.bn2_ = nn.GroupNorm(32, 128)

        self.conv1 = nn.Conv1d(128, 128, 1)
        self.conv1_ = nn.Conv1d(128, 128, 1)
        if norm_fn_name == "bn1d":
            self.bn1 = nn.BatchNorm1d(128)
            self.bn1_ = nn.BatchNorm1d(128)
        elif norm_fn_name == "In":
            self.bn1 = nn.InstanceNorm1d(128)
            self.bn1_ = nn.InstanceNorm1d(128)
        elif norm_fn_name == "gn":
            self.bn1 = nn.GroupNorm(32, 128)
            self.bn1_ = nn.GroupNorm(32, 128)

        
        if self.edge_pred: # and not self.mask_pred:
            self.conv_last = nn.Conv1d(128, 128, 1)            
            if mlp_dropout > 0:
                self.drop_last = nn.Dropout(0.5)
            else:
                self.drop_last = nn.Dropout(0.0)
            self.conv_e1 = nn.Conv1d(128, 64, 1)
            self.conv_e2 = nn.Conv1d(64, 32, 1)
            self.edge_branch = nn.Conv1d(32, 1, 1)
            if norm_fn_name == "bn1d":
                self.bn_last = nn.BatchNorm1d(128)
                self.bn_e1 = nn.BatchNorm1d(64)
                self.bn_e2 = nn.BatchNorm1d(32)
            elif norm_fn_name == "In":
                self.bn_last = nn.InstanceNorm1d(128)
                self.bn_e1 = nn.InstanceNorm1d(64)
                self.bn_e2 = nn.InstanceNorm1d(32)
            elif norm_fn_name == "gn":
                self.bn_last = nn.GroupNorm(32, 128)
                self.bn_e1 = nn.GroupNorm(16, 64)
                self.bn_e2 = nn.GroupNorm(8, 32)

        if self.outlier_pred: # and not self.mask_pred:
            self.conv_last_outlier = nn.Conv1d(128, 128, 1)
            if mlp_dropout > 0:
                self.drop_last_outlier = nn.Dropout(0.5)
            else:
                self.drop_last_outlier = nn.Dropout(0.0)
            self.conv_o1 = nn.Conv1d(128, 64, 1)
            self.conv_o2 = nn.Conv1d(64, 32, 1)
            self.outlier_branch = nn.Conv1d(32, 1, 1)
            if norm_fn_name == "bn1d":
                self.bn_last_outlier = nn.BatchNorm1d(128)
                self.bn_o1 = nn.BatchNorm1d(64)
                self.bn_o2 = nn.BatchNorm1d(32)
            elif norm_fn_name == "In":
                self.bn_last_outlier = nn.InstanceNorm1d(128)
                self.bn_o1 = nn.InstanceNorm1d(64)
                self.bn_o2 = nn.InstanceNorm1d(32)
            elif norm_fn_name == "gn":
                self.bn_last = nn.GroupNorm(32, 128)
                self.bn_e1 = nn.GroupNorm(16, 64)
                self.bn_e2 = nn.GroupNorm(8, 32)
        
        self.init_weights()
        
        self.decoder = nn.ModuleList()
        num_shared = decoder_num if not self.share_decoder else 1
        for _ in range(num_shared):
            decoder_tmp = nn.ModuleList()
            for i in range(decoder_layer_num):
                decoder_tmp.append(decoder)
            self.decoder.append(decoder_tmp)

        self.encoder_to_decoder_projection = nn.ModuleList()
        for i in range(encoder_layer_num): 
            self.encoder_to_decoder_projection.append(
                GenericMLP(
                    input_dim=128,
                    hidden_dims=[256, 256],
                    output_dim=decoder_dim,
                    norm_fn_name=norm_fn_name,  #"bn1d" "In" "gn"
                    activation="relu",
                    use_conv=True,
                    output_use_activation=True,
                    output_use_norm=True,
                    output_use_bias=False,
                )
            )

        
        self.pos_embedding = PositionEmbeddingCoordsSine(
            d_pos=decoder_dim, pos_type=position_embedding, query_with_normal=query_with_normal, normalize=False
        )


        self.query_projection = GenericMLP(
            input_dim=decoder_dim,
            hidden_dims=[decoder_dim],
            output_dim=decoder_dim,
            use_conv=True,
            output_use_activation=True,
            hidden_use_bias=True,
        )
        self.build_mlp_heads(dataset_config, decoder_dim, mlp_dropout, norm_fn_name)
        

        self.edge_embed_head = nn.Linear(2*decoder_dim, decoder_dim)
    
        self.plane_processor = PlaneProcessor(dataset_config)
    
    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            if isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0)
            if isinstance(m, nn.InstanceNorm2d):
                if m.affine:
                    nn.init.constant_(m.weight, 1.0)
                    nn.init.constant_(m.bias, 0)

    
    def build_mlp_heads(self, dataset_config, decoder_dim, mlp_dropout, norm_fn_name):
        mlp_func = partial(
            GenericMLP,
            norm_fn_name=norm_fn_name, #"bn1d" "In"
            activation="relu",
            use_conv=True,
            hidden_dims=[int(decoder_dim/2), int(decoder_dim/4)],
            dropout=mlp_dropout,
            input_dim=decoder_dim,
        )

        # Semantic class of the plane instance center(positive or negative)
        semcls_head = mlp_func(output_dim=dataset_config.num_semcls) # planar center class    #output_dim=dataset_config.num_semcls
        # geometry of the plane insatnce center(center_xyz)
        #center_head = mlp_func(output_dim=3)

        mlp_heads = [
            ("sem_cls_head", semcls_head),
        ]#("center_head", center_head)

        self.mlp_heads = nn.ModuleDict(mlp_heads)

    def get_query_embeddings(self, encoder_xyz, point_cloud_dims):  
        
        #Useing only furthest point sampling for center queries
        encoder_xyz = encoder_xyz.contiguous()
        query_inds = furthest_point_sample(encoder_xyz, self.num_queries)
        query_inds = query_inds.long()
        query_xyz = [torch.gather(encoder_xyz[..., x], 1, query_inds) for x in range(3)]
        query_xyz = torch.stack(query_xyz)
        query_xyz = query_xyz.permute(1, 2, 0)
            
        #print(query_xyz.shape)       
        pos_embed = self.pos_embedding(query_xyz, input_range=point_cloud_dims)
        query_embed = self.query_projection(pos_embed)
        return query_xyz, query_embed

    def _break_up_pc(self, pc):
        # pc may contain color/normals.
        xyz = pc[..., 0:3].contiguous()
        features = pc[..., 3:].transpose(1, 2).contiguous() if pc.size(-1) > 3 else None
        return xyz, features

    def run_encoder(self, point_clouds):
        xyz, features = self._break_up_pc(point_clouds)  

        fea = xyz
        l0_fea = fea.permute(0, 2, 1)
        l0_xyz = l0_fea

        l1_xyz, l1_fea = self.sa1(l0_xyz, l0_fea)
        l2_xyz, l2_fea = self.sa2(l1_xyz, l1_fea)
        l3_xyz, l3_fea = self.sa3(l2_xyz, l2_fea)
        l4_xyz, l4_fea = self.sa4(l3_xyz, l3_fea)
        #l4_xyz: batch x 3 x npoints
        #l4_fea: batch x channel x npoints
        
        enc_xyz_ms = []
        enc_features_ms = []
        

        #Att_FP4
        l3_fea = self.fp4(l3_xyz, l4_xyz, l3_fea, l4_fea)
        l3_fea = self.bn4(self.conv4(l3_fea))
        l3_xyz, l3_fea_att, enc_ind = self.encoder[0](
            l3_fea.permute(2, 0, 1), xyz=l3_xyz
        )
        enc_xyz_ms.append(l3_xyz)
        enc_features_ms.append(l3_fea_att)
        l3_fea_att = self.bn4_(self.conv4_(l3_fea_att.permute(1, 2, 0)))

        #Att_FP3
        l2_fea = self.fp3(l2_xyz, l3_xyz, l2_fea, l3_fea_att)
        l2_fea = self.bn3(self.conv3(l2_fea))
        l2_xyz, l2_fea_att, enc_ind = self.encoder[1](
            l2_fea.permute(2, 0, 1), xyz=l2_xyz
        )
        enc_xyz_ms.append(l2_xyz)
        enc_features_ms.append(l2_fea_att)
        l2_fea_att = self.bn3_(self.conv3_(l2_fea_att.permute(1, 2, 0)))
        
        #Att_FP2
        l1_fea = self.fp2(l1_xyz, l2_xyz, l1_fea, l2_fea_att)
        l1_fea = self.bn2(self.conv2(l1_fea))
        l1_xyz, l1_fea_att, enc_ind = self.encoder[2](
            l1_fea.permute(2, 0, 1), xyz=l1_xyz
        )
        enc_xyz_ms.append(l1_xyz)
        enc_features_ms.append(l1_fea_att)
        l1_fea_att = self.bn2_(self.conv2_(l1_fea_att.permute(1, 2, 0)))

        #Att_FP1
        l0_fea = self.fp1(l0_xyz, l1_xyz, None, l1_fea_att)
        l0_fea = self.bn1(self.conv1(l0_fea))
        l0_xyz, l0_fea_att, enc_ind = self.encoder[3](
            l0_fea.permute(2, 0, 1), xyz=l0_xyz
        )
        enc_xyz_ms.append(l0_xyz)
        enc_features_ms.append(l0_fea_att)
        l0_fea_att = self.bn1_(self.conv1_(l0_fea_att.permute(1, 2, 0)))

        
        '''
        fea_multi_scale = []
        xyz_multi_scale = []
        fea_multi_scale.append(self.bn4(self.conv4(l3_fea)))
        xyz_multi_scale.append(l3_xyz)
        fea_multi_scale.append(self.bn3(self.conv3(l2_fea)))
        xyz_multi_scale.append(l2_xyz)
        fea_multi_scale.append(self.bn2(self.conv2(l1_fea)))
        xyz_multi_scale.append(l1_xyz)
        fea_multi_scale.append(self.bn1(self.conv1(l0_fea)))
        xyz_multi_scale.append(l0_xyz)
        

        enc_xyz_ms = []
        enc_features_ms = []
        for i in range(self.encoder_layer_num):
            fea = fea_multi_scale[i].permute(2, 0, 1)
            xyz = xyz_multi_scale[i]
            enc_xyz_i, enc_features_i, enc_ind_i = self.encoder[i](
                fea, xyz=xyz
            )
            enc_xyz_ms.append(enc_xyz_i)
            enc_features_ms.append(enc_features_i)
        '''
        #encoder need: npoints x batch x channel
        '''
        l0_fea = l0_fea.permute(2, 0, 1)
        enc_xyz, enc_features, enc_ind = self.encoder(
            l0_fea, xyz=l0_xyz
        )
        '''
        #print(enc_xyz.shape)
        #print(l0_xyz.shape)
        #print(enc_features.shape)
        #print(l0_fea.shape)
        
        if self.edge_pred and not self.outlier_pred:
            #enc_fea = enc_features_ms[-1].permute(1, 2, 0)
            interm_fea = self.drop_last(self.bn_last(self.conv_last(l0_fea_att)))
            #interm_fea = self.drop1(self.bn1(self.conv1(l0_fea)))
            edge_fea = F.relu(self.bn_e2(self.conv_e2(F.relu(self.bn_e1(self.conv_e1(interm_fea))))))
            edge_pred = self.edge_branch(edge_fea).permute(0, 2, 1)

            return enc_xyz_ms, enc_features_ms, edge_pred 
        elif self.edge_pred and self.outlier_pred:
            #enc_fea = enc_features_ms[-1].permute(1, 2, 0)
            interm_fea = self.drop_last(self.bn_last(self.conv_last(l0_fea_att)))
            #interm_fea = self.drop1(self.bn1(self.conv1(l0_fea)))
            edge_fea = F.relu(self.bn_e2(self.conv_e2(F.relu(self.bn_e1(self.conv_e1(interm_fea))))))
            edge_pred = self.edge_branch(edge_fea).permute(0, 2, 1)

            interm_fea_outlier = self.drop_last_outlier(self.bn_last_outlier(self.conv_last_outlier(l0_fea_att)))
            #interm_fea = self.drop1(self.bn1(self.conv1(l0_fea)))
            outlier_fea = F.relu(self.bn_o2(self.conv_o2(F.relu(self.bn_o1(self.conv_o1(interm_fea_outlier))))))
            outlier_pred = self.outlier_branch(outlier_fea).permute(0, 2, 1)


            return enc_xyz_ms, enc_features_ms, edge_pred, outlier_pred


        else:
            return enc_xyz_ms, enc_features_ms
    
    
    def get_edge_prediction(self, edge_pred):
        """
        Parameters:
            src_point: batch x npoints x 3 tensor of src XYZ coords
            pred_offset: batch x npoints x 3
        """
        edge_prob = torch.sigmoid(edge_pred)
        
        edge_prediction = {
            "edge_logits": edge_pred,
            "edge_prob": edge_prob,
        }

        return edge_prediction
    
    def get_outlier_prediction(self, outlier_pred):
        """
        Parameters:
            src_point: batch x npoints x 3 tensor of src XYZ coords
            pred_offset: batch x npoints x 3
        """
        outlier_prob = torch.sigmoid(outlier_pred)
        
        outlier_prediction = {
            "outlier_logits": outlier_pred,
            "outlier_prob": outlier_prob,
        }

        return outlier_prediction

    
    def point_to_plane_dist(self, point, normal_vec, coor_mean):
        """
        :param point refers to edge_point
        :param normal_vec refers to the normal vector of the plane
        :param coor_mean refers to the mean point on the plane 
        """
        diff = point - coor_mean
        #numerator = torch.abs(torch.dot(diff, normal_vec))
        #print(normal_vec)
        numerator = torch.abs(diff @ normal_vec)
        #print(numerator)
        #assert 1==0, "3333"
        denominator = torch.norm(normal_vec)
        
        distance = numerator / denominator

        return distance

    def get_plane_predictions(self, xyz, point_cloud_dims, plane_features, enc_features, edge_pred):
        """
        Parameters:
            query_xyz: batch x nqueries x 3 tensor of query XYZ coords
            point_cloud_dims: List of [min, max] dims of point cloud
                              min: batch x 3 tensor of min XYZ coords
                              max: batch x 3 tensor of max XYZ coords
            plane_features: num_layers x num_queries x batch x channel
        """
        # plane_features change to (num_layers x batch) x channel x num_queries
        plane_features = plane_features.permute(0, 2, 3, 1)
        num_layers, batch, channel, num_queries = (
            plane_features.shape[0],
            plane_features.shape[1],
            plane_features.shape[2],
            plane_features.shape[3],
        )
        plane_features_ = plane_features.reshape(num_layers * batch, channel, num_queries)

        
        # mlp head outputs are (num_layers x batch) x noutput x nqueries, so transpose last two dims
        cls_logits = self.mlp_heads["sem_cls_head"](plane_features_).transpose(1, 2)

        # center_offset = (
        #     (self.mlp_heads["center_head"](plane_features_).sigmoid().transpose(1, 2) - 0.5) * 2
        # )


        # reshape outputs to num_layers x batch x nqueries x noutput
        cls_logits = cls_logits.reshape(num_layers, batch, num_queries, -1)

        #center_offset = center_offset.reshape(num_layers, batch, num_queries, -1)
  

        outputs = []
        enc_features = enc_features.permute(1, 0, 2)
        query_features = plane_features.permute(0, 1, 3, 2)
        for l in range(num_layers):
            #center_normalized = self.plane_processor.compute_predicted_center(
            #    center_offset[l], query_xyz[:, :, :3]
            #)
        
            qry_features = query_features[l]
        
            refined_masks_heatmaps= []
            initial_masks_heatmaps = []
            if self.edge_pred and self.boundary_aware_mask:
                if self.is_training == True or self.curr_epoch > 100:
                    #print(self.is_training)
                    #print(self.curr_epoch)
                    #print(1)
                    #assert 1==0, "1"
                    if (l+1) % 4 != 0:
                        continue

                    for b in range(batch):
                        edge_mask = edge_pred[b].squeeze() < 0
                        #print(edge_mask.shape)
                        edge_coor = xyz[b, edge_mask, :3]
                        plane_prob_all = enc_features[b] @ qry_features[b].T # all plane heatmaps prediction
                        plane_prob_refined = []
                        for q in range(num_queries):
                            plane_prob = plane_prob_all[:, q]
                            plane_mask = torch.logical_and(~edge_mask, plane_prob > 0)
                            plane_coor = xyz[b, plane_mask, :3]
                            if len(plane_coor) >= 3 and len(edge_coor) > 0:
                                #plane fitting
                                coors_mean = torch.mean(plane_coor.float(), dim=0)
                                coors_center = plane_coor - coors_mean
                                cov_matrix = torch.mm(coors_center.t(), coors_center) / (len(coors_center) - 1)
                                eignvalues, eignvectors = torch.linalg.eigh(cov_matrix)
                                eignvalues, eignvectors = eignvalues.flip(0), eignvectors.flip(1)
                                normal_vec = eignvectors[:, 2]
                        
                                #edge faetures refined (enc_features + edge_to_plane_dist)
                                e2p_dist = self.point_to_plane_dist(edge_coor, normal_vec, coors_mean)
                                #dimension expand & feats cantanate
                                dist_embed = e2p_dist.reshape(len(edge_coor), -1).repeat(1, enc_features[b].shape[1])
                                edge_feats = torch.cat((enc_features[b, edge_mask, :], dist_embed), dim=1)
                                edge_feats_proj = self.edge_embed_head(edge_feats)
                                plane_prob[edge_mask] = edge_feats_proj @ qry_features[b][q].T

                            plane_prob_refined.append(plane_prob)
                    
                        refined_masks_heatmaps.append(torch.vstack(plane_prob_refined).T)
                        initial_masks_heatmaps.append(enc_features[b] @ qry_features[b].T)
                else:
                    #print(2)
                    #assert 1==0, "2"
                    for b in range(batch):
                        initial_masks_heatmaps.append(enc_features[b] @ qry_features[b].T)
                    #print(masks_heatmaps[0])    
                        
            else:
                for b in range(batch):
                    initial_masks_heatmaps.append(enc_features[b] @ qry_features[b].T)
                    #print(masks_heatmaps[0]) 
            
            
            initial_masks_heatmaps = torch.cat(initial_masks_heatmaps)
            #rint(masks_pred.shape)
            #rint(masks_pred)
            initial_masks_heatmaps = initial_masks_heatmaps.reshape(batch, enc_features.shape[1], num_queries)

            if refined_masks_heatmaps:
                refined_masks_heatmaps = torch.cat(refined_masks_heatmaps)
                refined_masks_heatmaps = refined_masks_heatmaps.reshape(batch, enc_features.shape[1], num_queries)
            else:
                refined_masks_heatmaps = None

            
            #assert 1==0, '111'
            #rint(masks_pred.shape)
            #rint(masks_pred)
            #assert 1==0, 'plane_features'
            
            # below are not used in computing loss (only for matching/mAP eval)
            # we compute them with no_grad() so that distributed training does not complain about unused variables
            with torch.no_grad():
                semcls_prob, object_prob = self.plane_processor.compute_objectness_and_cls_prob(cls_logits[l])
            
            if not self.mask_pred:
                plane_prediction = {
                    "sem_cls_logits": cls_logits[l], 
                    #"center_normalized": center_normalized.contiguous(),
                
                    "coordinates": xyz[:, :, :].contiguous(),
                    #"query_offset": center_offset[l],
                
                    "sem_cls_prob": semcls_prob,
                    #"objectness_prob": object_prob,  
                }
            else:
                plane_prediction = {
                    "sem_cls_logits": cls_logits[l], 
                    #"mask_heatmaps": masks_heatmaps.contiguous(),
                    "initial_mask_heatmaps": initial_masks_heatmaps.contiguous(),
                    "refined_mask_heatmaps": refined_masks_heatmaps.contiguous() if refined_masks_heatmaps is not None else None,
                    #"center_normalized": center_normalized.contiguous(),
                
                    "coordinates": xyz[:, :, :].contiguous(),
                    #"query_offset": center_offset[l],
                
                    "sem_cls_prob": semcls_prob,
                    #"objectness_prob": object_prob,  
                }

            outputs.append(plane_prediction)
        
        final_outputs = outputs[-1]
        aux_outputs = outputs[:-1]
        

        return {
            "outputs": final_outputs,  # output from last layer of decoder
            "aux_outputs": aux_outputs,  # output from intermediate layers of decoder
        }

    def forward(self, inputs): 
        point_src = inputs["point_clouds"]
        point_clouds = inputs["point_clouds_normalized"]
        if "curr_epoch" and "train" in inputs:
            self.curr_epoch = inputs["curr_epoch"]
            self.is_training = inputs["train"]

        #rg_centers = inputs["rg_center_normalized"]
        #rg_centers_num = inputs["rg_center_present"]

        pc = point_clouds[:, :, :3]
        edge_pred = None
        if self.edge_pred and not self.outlier_pred:
            enc_xyz_ms, enc_features_ms, edge_pred = self.run_encoder(pc)
        elif self.edge_pred and self.outlier_pred:
            enc_xyz_ms, enc_features_ms, edge_pred, outlier_pred = self.run_encoder(pc)
        else:
            enc_xyz_ms, enc_features_ms = self.run_encoder(pc)
        
        for i in range(self.encoder_layer_num):
            enc_features_ms[i] = self.encoder_to_decoder_projection[i](
                enc_features_ms[i].permute(1, 2, 0)
            ).permute(2, 0, 1)

        point_cloud_dims = [
            inputs["point_cloud_dims_min"],
            inputs["point_cloud_dims_max"],
        ]
           
        enc_pos_ms = []
        for i in range(self.encoder_layer_num):
            enc_xyz_i = enc_xyz_ms[i].permute(0, 2, 1)
            enc_pos_i = self.pos_embedding(enc_xyz_i, input_range=point_cloud_dims)
            enc_pos_i = enc_pos_i.permute(2, 0, 1)
            enc_pos_ms.append(enc_pos_i)

        
        #print("encoder features: npoints x batch x channel")
        #print(enc_features.size())
        # encoder features: npoints x batch x channel
        # encoder xyz:  batch x 3 x npoints
        
        #enc_xyz = enc_xyz.permute(0, 2, 1)
        enc_xyz_full = enc_xyz_ms[-1].permute(0, 2, 1)
        query_xyz, query_embed = self.get_query_embeddings(enc_xyz_full, point_cloud_dims)
        query_embed = query_embed.permute(2, 0, 1)
        #enc_pos = self.pos_embedding(enc_xyz, input_range=point_cloud_dims)

        #print("enc_pos.size()")
        #print(enc_pos.size())
        # decoder expects: npoints x batch x channel

        #enc_pos = enc_pos.permute(2, 0, 1)
        

        query_fea = torch.zeros_like(query_embed)
        print(query_fea.shape)
        

        plane_features = []
        for decoder_id in range(self.decoder_num):
            if self.share_decoder:
                decoder_id = 0
            for i in range(self.decoder_layer_num):
                #print(i)
                #print(f"enc_features[i]: {enc_features_ms[i].shape}")
                #print(f"enc_pos_ms[i]: {enc_pos_ms[i].shape}")              
                query_fea = self.decoder[decoder_id][i](
                    query_fea, enc_features_ms[i], query_pos=query_embed, pos=enc_pos_ms[i]
                )[0]
                #print(f"query_fea: {query_fea.shape}")
                plane_features.append(query_fea)
        
        plane_features = torch.stack(plane_features)
        
        
        plane_predictions = self.get_plane_predictions(
            point_clouds, point_cloud_dims, plane_features, enc_features_ms[-1], edge_pred
        )

        
        if self.edge_pred and not self.outlier_pred:
            edge_predictions = self.get_edge_prediction(
                edge_pred
            )
            
            return edge_predictions, plane_predictions
        elif self.edge_pred and self.outlier_pred:
            edge_predictions = self.get_edge_prediction(
                edge_pred
            )
            outlier_predictions = self.get_outlier_prediction(
                outlier_pred
            )

            
            return edge_predictions, outlier_predictions, plane_predictions

       
        return plane_predictions





def build_encoder(args):
    encoder_layer = TransformerEncoderLayer(
        d_model=args.enc_dim,
        nhead=args.enc_nhead,
        dim_feedforward=args.enc_ffn_dim,
        dropout=args.enc_dropout,
        activation=args.enc_activation,
    )
    encoder = TransformerEncoder(
        encoder_layer=encoder_layer, num_layers=args.enc_nlayers
    )
    
    return encoder


def build_decoder(args):
    decoder_layer = TransformerDecoderLayer(
        d_model=args.dec_dim,
        nhead=args.dec_nhead,
        dim_feedforward=args.dec_ffn_dim,
        dropout=args.dec_dropout,
    )
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           
    decoder = TransformerDecoder(
        decoder_layer, num_layers=args.dec_nlayers, return_intermediate=False
    )
    return decoder


def build_RoofSeg(args, dataset_config):
    encoder = build_encoder(args)
    decoder = build_decoder(args)
    model = Model_RoofSeg(
        encoder,
        decoder,
        dataset_config,
        encoder_layer_num=args.encoder_layer_num,
        decoder_layer_num=args.decoder_layer_num,
        decoder_num=args.decoder_num,
        share_decoder=args.share_decoder,
        encoder_dim=args.enc_dim,
        decoder_dim=args.dec_dim,
        mlp_dropout=args.mlp_dropout,
        num_queries=args.nqueries,
        use_normal=args.use_normal,
        query_with_normal=args.query_with_normal,
        use_center_proposal=args.use_center_proposal,
        mask_pred = args.mask_pred,
        not_use_encoder = args.not_use_encoder,
        edge_pred = args.edge_pred,
        outlier_pred = args.outlier_pred,
        boundary_aware_mask = args.boundary_aware_mask,
        norm_fn_name = args.norm_fn_name,
    )

    output_processor = PlaneProcessor(dataset_config)

    return model, output_processor


MODEL_FUNCS = {
    "RoofSeg": build_RoofSeg,
}


def build_model(args, dataset_config):
    model, processor = MODEL_FUNCS[args.model_name](args, dataset_config)
    return model, processor