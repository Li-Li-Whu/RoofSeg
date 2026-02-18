# Copyright (c) Facebook, Inc. and its affiliates.
import torch
import math
import torch.nn as nn
import numpy as np
import torch.nn.functional as F

from utils.dist import all_reduce_average
from utils.misc import huber_loss
from scipy.optimize import linear_sum_assignment

#torch.set_printoptions(threshold=np.inf) 

def batch_dice_loss(inputs: torch.Tensor, targets: torch.Tensor):
    """
    Compute the DICE loss, similar to generalized IOU for masks
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
    """
    inputs = inputs.sigmoid()
    inputs = inputs.flatten(1)
    numerator = 2 * torch.einsum("nc,mc->nm", inputs, targets)
    denominator = inputs.sum(-1)[:, None] + targets.sum(-1)[None, :]
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss


# batch_dice_loss_jit = torch.jit.script(
#     batch_dice_loss
# )  # type: torch.jit.ScriptModule

batch_dice_loss_jit = batch_dice_loss


def batch_sigmoid_ce_loss(inputs: torch.Tensor, targets: torch.Tensor):
    """
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
    Returns:
        Loss tensor
    """
    hw = inputs.shape[1]

    pos = F.binary_cross_entropy_with_logits(
        inputs, torch.ones_like(inputs), reduction="none"
    )
    neg = F.binary_cross_entropy_with_logits(
        inputs, torch.zeros_like(inputs), reduction="none"
    )

    loss = torch.einsum("nc,mc->nm", pos, targets) + torch.einsum(
        "nc,mc->nm", neg, (1 - targets)
    )

    return loss / hw


# batch_sigmoid_ce_loss_jit = torch.jit.script(
#     batch_sigmoid_ce_loss
# )  # type: torch.jit.ScriptModule
batch_sigmoid_ce_loss_jit = batch_sigmoid_ce_loss


def dice_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    num_masks: float,
):
    """
    Compute the DICE loss, similar to generalized IOU for masks
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
    """
    inputs = inputs.sigmoid()
    inputs = inputs.flatten(1)
    numerator = 2 * (inputs * targets).sum(-1)
    denominator = inputs.sum(-1) + targets.sum(-1)
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss.sum() / num_masks


# dice_loss_jit = torch.jit.script(dice_loss)  # type: torch.jit.ScriptModule
dice_loss_jit = dice_loss

def sigmoid_ce_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    map_weights: torch.Tensor,
    num_masks: float,
):
    """
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
    Returns:
        Loss tensor
    """
    loss = F.binary_cross_entropy_with_logits(
        inputs, targets, map_weights, reduction="none"
    )

    return loss.mean(1).sum() / num_masks

# sigmoid_ce_loss_jit = torch.jit.script(
#     sigmoid_ce_loss
# )  # type: torch.jit.ScriptModule
sigmoid_ce_loss_jit = sigmoid_ce_loss


def check_nan(tensor, message="Check point"):
    if torch.isnan(tensor).any():
        print(f"NaN detected at {message}")
        raise ValueError(f"NaN detected at {message}")

class Matcher(nn.Module):
    def __init__(self, cost_class, cost_mask, cost_dice, mask_pred):
        """
        Parameters:
            cost_class:
        Returns:

        """
        super().__init__()
        self.cost_class = cost_class
        self.cost_mask = cost_mask
        self.cost_dice = cost_dice
        self.mask_pred = mask_pred
        #self.cost_objectness = cost_objectness
        

    @torch.no_grad()
    def forward(self, outputs, targets):

        batchsize = outputs["sem_cls_prob"].shape[0]
        nqueries = outputs["sem_cls_prob"].shape[1]
        ngt = targets["gt_plane_sem_cls_label"].shape[1]
    
        nactual_gt = targets["nactual_gt"]

        # classification cost: batch x nqueries x ngt matrix
        pred_cls_prob = outputs["sem_cls_prob"]
        gt_plane_sem_cls_labels = (
            targets["gt_plane_sem_cls_label"]
            .unsqueeze(1)
            .expand(batchsize, nqueries, ngt)
        )

    
        pred_cls_neg = 1 - outputs["sem_cls_prob"]
        pred_cls_prob = torch.cat((pred_cls_neg, pred_cls_prob), dim=-1)
        #print(pred_cls_prob.size())
        
        class_mat = -torch.gather(pred_cls_prob, 2, gt_plane_sem_cls_labels)
        

        #center_mat = outputs["center_dist"].detach()
        #mask_cost_map: (batch, n_queries, n_tgt)

        cost_mask = torch.zeros((batchsize, nqueries, ngt), dtype=torch.float32, device=class_mat.device)
        cost_dice = torch.zeros((batchsize, nqueries, ngt), dtype=torch.float32, device=class_mat.device)
        for b in range(batchsize):
            #mask_pred = outputs["mask_heatmaps"][b].T
            if outputs["refined_mask_heatmaps"] is not None:
                mask_pred = outputs["refined_mask_heatmaps"][b].T
            else:
                mask_pred = outputs["initial_mask_heatmaps"][b].T

            mask_tgt = targets["mask_tgt"][b]
            cost_mask[b] = batch_sigmoid_ce_loss_jit(mask_pred, mask_tgt)
            cost_dice[b] = batch_dice_loss_jit(mask_pred, mask_tgt)


        final_cost = (
            self.cost_class * class_mat 
            + self.cost_mask * cost_mask
            + self.cost_dice * cost_dice
        )#+ self.cost_objectness * objectness_mat + self.cost_center * center_mat 
        
        final_cost = final_cost.detach().cpu().numpy()

        assignments = []

        # auxiliary variables useful for batched loss computation
        batch_size, nprop = final_cost.shape[0], final_cost.shape[1]
        per_prop_gt_inds = torch.zeros(
            [batch_size, nprop], dtype=torch.int64, device=pred_cls_prob.device
        )
        proposal_matched_mask = torch.zeros(
            [batch_size, nprop], dtype=torch.float32, device=pred_cls_prob.device
        )

        
        for b in range(batchsize):
            assign = []

            if nactual_gt[b] > 0:
                assign = linear_sum_assignment(final_cost[b, :, : nactual_gt[b]])
                assign = [
                    torch.from_numpy(x).long().to(device=pred_cls_prob.device)
                    for x in assign
                ]
                per_prop_gt_inds[b, assign[0]] = assign[1]
                proposal_matched_mask[b, assign[0]] = 1
            assignments.append(assign)

        return {
            "assignments": assignments,
            "per_prop_gt_inds": per_prop_gt_inds,
            "proposal_matched_mask": proposal_matched_mask,
        }


#loss_function for predicted planar centers(center_xyz, label_class)
class SetCriterion_plane(nn.Module):
    def __init__(self, matcher, dataset_config, loss_weight_dict, mask_pred, weight_loss):
        super().__init__()
        self.mask_pred = mask_pred
        self.weight_loss = weight_loss
        self.dataset_config = dataset_config
        self.matcher = matcher
        self.loss_weight_dict = loss_weight_dict

        semcls_percls_weights = torch.ones(dataset_config.num_semcls + 1)
        semcls_percls_weights[-1] = loss_weight_dict["loss_no_object_weight"]
        del loss_weight_dict["loss_no_object_weight"]
        self.register_buffer("semcls_percls_weights", semcls_percls_weights)
        

        self.loss_functions = {
            "loss_sem_cls": self.loss_sem_cls,
            "loss_mask": self.loss_mask,
            "loss_plane": self.loss_plane,
            # this isn't used during training and is logged for debugging.
            # thus, this loss does not have a loss_weight associated with it.
            # this loss for logging difference between predicted planar centers' num and targets planar centers' num
            "loss_cardinality": self.loss_cardinality,
        }



    def loss_mask(self, outputs, targets, assignments):
        loss_mask_ce_initial, loss_dice_initial = self.loss_mask_base(outputs["initial_mask_heatmaps"], targets, assignments)
        if outputs["refined_mask_heatmaps"] is not None:
            loss_mask_ce_refined, loss_dice_refined = self.loss_mask_base(outputs["refined_mask_heatmaps"], targets, assignments)
            return {
                "loss_mask_ce_initial": loss_mask_ce_initial, "loss_dice_initial": loss_dice_initial,
                "loss_mask_ce_refined": loss_mask_ce_refined, "loss_dice_refined": loss_dice_refined,
            }
        return{
            "loss_mask_ce_initial": loss_mask_ce_initial, "loss_dice_initial": loss_dice_initial,
        }

 
    def loss_mask_base(self, outputs, targets, assignments):
        #batch_size = outputs["mask_heatmaps"].shape[0]
        #pred_mask = outputs["mask_heatmaps"]
        batch_size = outputs.shape[0]
        pred_mask = outputs

        tgt_mask = targets["mask_tgt"]
        neighbour_indices_all = targets["neighbour_indices"]

        loss_mask_ce = []
        loss_dice = []
        for b in range(batch_size):
            pred_id = assignments["assignments"][b][0]
            tgts_id = assignments["assignments"][b][1]
            
            #assert 1==0, '111'
            pt_mask = pred_mask[b][:, pred_id].T
            gt_mask = tgt_mask[b][tgts_id, :]
            num_masks = torch.tensor(pt_mask.shape[0])

            indice_sorted = neighbour_indices_all[b]
            K = 30
            map_mask = (pt_mask > 0).int()
            map_weight = torch.ones((map_mask.shape[0], map_mask.shape[1]), dtype=torch.float32, device=pt_mask.device)
            # print(f"map_weight: {map_weight.shape}")
            for i in range(len(map_mask)):
                map_mask_i = map_mask[i, :]
                map_local_label = map_mask_i[indice_sorted].sum(-1)
                map_smooth = map_mask_i * map_local_label + (1 - map_mask_i) * (K - map_local_label)
                map_outlier = map_smooth < K / 2
                if self.weight_loss:
                    N_out = map_outlier.sum()
                    N_all = len(map_mask_i)  
                    # print(f"N_out: {N_out.shape}")
                    # print(f"outlier: {map_outlier.shape}")
                    # print(map_outlier)
                    # print(f"map_smooth: {map_smooth.shape}")
                    # print(map_smooth)
                    map_weight[i, map_outlier] =(N_all / N_out - 1) * (1 - map_smooth[map_outlier] / K)   #10.0

                else:
                    map_weight[i, map_outlier] = 1.0
            
            loss_mask_ce.append(sigmoid_ce_loss_jit(pt_mask, gt_mask, map_weight, num_masks))
            loss_dice.append(dice_loss_jit(pt_mask, gt_mask, num_masks))
        
        return torch.stack(loss_mask_ce).mean(-1), torch.stack(loss_dice).mean(-1),
        #{"loss_mask_ce": torch.stack(loss_mask_ce).mean(-1),
        #"loss_dice": torch.stack(loss_dice).mean(-1),}
    
    def point_to_plane_dist(self, coors, normal_vec, coors_mean):
        diff = coors - coors_mean
        #numerator = torch.abs(torch.dot(diff, normal_vec))
        #print(normal_vec)
        numerator = torch.abs(diff @ normal_vec)
        #print(numerator)
        #assert 1==0, "3333"
        denominator = torch.norm(normal_vec)
        
        distance = numerator / denominator

        return distance



    def loss_plane(self, outputs, targets, assignments):
        loss_plane_initial = self.loss_plane_base(outputs["initial_mask_heatmaps"], outputs["coordinates"], targets, assignments)
        if outputs["refined_mask_heatmaps"] is not None:

            loss_plane_refined = self.loss_plane_base(outputs["refined_mask_heatmaps"], outputs["coordinates"], targets, assignments)

            return {
                "loss_plane_initial": loss_plane_initial,
                "loss_plane_refined": loss_plane_refined, 
            }
        
        return{
            "loss_plane_initial": loss_plane_initial,
        }


    def loss_plane_base(self, outputs, coors, targets, assignments):
        """
        Compute the losses related to the planes (related to masks): point_to_plane_dist.
        outputs dicts must contain the key "coordinates"
        """
        #assert "coordinates" in outputs

        #batch_size = outputs["mask_heatmaps"].shape[0]
        #pred_mask = outputs["mask_heatmaps"]
        batch_size = outputs.shape[0]
        pred_mask = outputs
        #print(pred_mask[0].sigmoid())
        coordinates = coors #outputs["coordinates"]
        plane_loss = 0.0
        for b in range(batch_size):
            pred_id = assignments["assignments"][b][0]
            #print(pred_id)
            plane_mask = pred_mask[b][:, pred_id].T
            #print(plane_mask.sigmoid)
            plane_mask = plane_mask.sigmoid() > 0.5
            #print(plane_mask.sum(-1))
            #assert 1==0, "111"
            k = 0
            dist_plane = 0.0
            for i in range(len(plane_mask)):
                mask = plane_mask[i]
                #print(mask.sum(-1))
                #print(mask)
                #print(plane_mask.sigmoid())
                #assert 1==0, '000'
                if mask.sum(-1) >= 3:
                    k+=1
                    coors = coordinates[b][mask, :3]
                    # print(coors.shape)
                    # print(coors)
                    # assert 1==0

                    coors_mean = torch.mean(coors.float(), dim=0)
                    coors_center = coors - coors_mean
                    cov_matrix = torch.mm(coors_center.t(), coors_center) / (len(coors_center) - 1)
                    # if torch.isnan(cov_matrix).any() or torch.isinf(cov_matrix).any():
                    #     print("Error: Covariance matrix contains NaN or Inf!")
                    cov_matrix += torch.eye(3, device=cov_matrix.device) * 1e-6
                    # eignvalues, eignvectors = torch.linalg.eigh(cov_matrix)
                    try:
                        # transform to cpu, double
                        cov_matrix_cpu = cov_matrix.detach().cpu().double() 
                        eignvalues_cpu, eignvectors_cpu = torch.linalg.eigh(cov_matrix_cpu)
                        
                        eignvalues = eignvalues_cpu.to(cov_matrix.device).float()
                        eignvectors = eignvectors_cpu.to(cov_matrix.device).float()
                        
                    except RuntimeError as e:
                        print(f"SVD/Eig failed: {e}")
                        eignvalues = torch.zeros(3, device=cov_matrix.device)
                        eignvectors = torch.eye(3, device=cov_matrix.device)

                    # assert 1==0
                    eignvalues, eignvectors = eignvalues.flip(0), eignvectors.flip(1)
                    normal_vec = eignvectors[:, 2]

                    dist = self.point_to_plane_dist(coors, normal_vec, coors_mean)
                    dist_plane += dist.sum() / len(dist)
            if k != 0:
                dist_plane = dist_plane / k

            plane_loss += dist_plane 
        
        return plane_loss / batch_size
        #{"loss_plane": plane_loss / batch_size}

   
    
    
    @torch.no_grad()
    def loss_cardinality(self, outputs, targets, assignments):
        # Count the number of predictions that are positive centers
        # Cardinality is the error between predicted #positive centers and ground truth centers

        #pred_logits = outputs["sem_cls_logits"]
        # Count the number of predictions that are NOT "positive" (which is the last class)
        #pred_objects = (pred_logits.argmax(-1) != pred_logits.shape[-1] - 1).sum(1)

        pred_prob = outputs["sem_cls_prob"]
        pred_objects = (pred_prob > 0.5).sum(1)
        card_err = F.l1_loss(pred_objects.float(), targets["nactual_gt"])
        return {"loss_cardinality": card_err}
    

    def loss_sem_cls(self, outputs, targets, assignments):
        pred_logits = outputs["sem_cls_logits"]
        gt_plane_label = torch.gather(
            targets["gt_plane_sem_cls_label"], 1, assignments["per_prop_gt_inds"]
        )

        gt_plane_label[assignments["proposal_matched_mask"].int() == 0] = (
            0
        ) #binary: 0 || multi: pred_logits.shape[-1] - 1
        
        #pred_logits = pred_logits.squeeze(-1)
        
        #print(pred_logits.size())
        #print(gt_plane_label.size())
        gt_plane_label = gt_plane_label.float()
        loss = F.binary_cross_entropy_with_logits(
            pred_logits,
            gt_plane_label.unsqueeze(-1),
            pos_weight=torch.tensor(2, device=pred_logits.device),
            reduction="mean",
        )
        #assert 1==0, "111111111"
        '''
        loss = F.cross_entropy(
            pred_logits.transpose(2, 1),
            gt_plane_label,
            self.semcls_percls_weights,
            reduction="mean",
        )
        '''
        return {"loss_sem_cls": loss}

    


    def single_output_forward(self, outputs, targets, interm = False):
        
        #output_center = outputs["center_normalized"]
        #center_dist = torch.cdist(
        #    output_center, targets["gt_plane_center_normalized"], p=1
        #)
        #outputs["center_dist"] = center_dist

        if interm == False:
           print("*"*20)
           #print(targets["scan_name"])
           print("*"*20)

        
        assignments = self.matcher(outputs, targets)

    
        losses = {}
        for k in self.loss_functions:
            loss_wt_key = k + "_weight"
            if (
                loss_wt_key in self.loss_weight_dict
                and self.loss_weight_dict[loss_wt_key] > 0
            ) or loss_wt_key not in self.loss_weight_dict:
                # only compute losses with loss_wt > 0
                # certain losses like cardinality are only logged and have no loss weight
                curr_loss = self.loss_functions[k](outputs, targets, assignments)
                losses.update(curr_loss)

        final_loss = 0
        for k in self.loss_weight_dict:
            if self.loss_weight_dict[k] > 0:
                # losses[k.replace("_weight", "")] *= self.loss_weight_dict[k]
                # final_loss += losses[k.replace("_weight", "")]
                if k == "loss_mask_ce_weight" or k=="loss_dice_weight" or k=="loss_plane_weight":
                    losses[k.replace("_weight", "") + "_initial"] *= self.loss_weight_dict[k]
                    final_loss += losses[k.replace("_weight", "") + "_initial"]
                    if "loss_mask_ce_refined" in losses:
                        losses[k.replace("_weight", "") + "_refined"] *= self.loss_weight_dict[k]
                        final_loss += losses[k.replace("_weight", "") + "_refined"]
             
                else:
                    losses[k.replace("_weight", "")] *= self.loss_weight_dict[k]
                    final_loss += losses[k.replace("_weight", "")]
        return final_loss, losses, assignments


    def forward(self, outputs, targets):
        nactual_gt = targets["gt_plane_present"].sum(axis=1).long()
        num_planes = torch.clamp(all_reduce_average(nactual_gt.sum()), min=1).item()
        targets["nactual_gt"] = nactual_gt
        targets["num_planes"] = num_planes
        targets[
            "num_planes_replica"
        ] = nactual_gt.sum().item()  # number of planes on this worker for dist training
        
        
        #print(outputs["outputs"]["mask_heatmaps"])
        #print(outputs["outputs"]["mask_heatmaps"].shape)

        #assert 1==0, '222'
        interm = False
        loss, loss_dict, assignments = self.single_output_forward(outputs["outputs"], targets, interm)


        if "aux_outputs" in outputs:
            for k in range(len(outputs["aux_outputs"])):
                interm = True
                interm_loss, interm_loss_dict, _ = self.single_output_forward(
                    outputs["aux_outputs"][k], targets, interm
                )

                loss += interm_loss
                for interm_key in interm_loss_dict:
                    loss_dict[f"{interm_key}_{k}"] = interm_loss_dict[interm_key]
        #print(loss)
        return loss, loss_dict, assignments


class SetCriterion_point(nn.Module):
    def __init__(self, dataset_config, loss_weight_dict, weight_loss, outlier_pred):
        super().__init__()
        self.dataset_config = dataset_config      
        self.loss_weight_dict = loss_weight_dict
        self.weight_loss = weight_loss
        self.outlier_pred = outlier_pred
        
        if not self.outlier_pred:
            self.loss_functions = {
                "loss_edge": self.loss_edge,
            }
        else:
            self.loss_functions = {
                "loss_edge": self.loss_edge,
                "loss_outlier": self.loss_outlier,
            }

    
    def loss_edge(self, outputs, targets):
        # point_offset_dist is the L1 norm distance between predicted offset and ground truth offset for each point
        
        batch_size = targets["point_clouds"].shape[0]
        npoints = targets["point_clouds"].shape[1]

        #tgt_centers = targets["gt_plane_center_normalized"]
        #centers_label = targets["gt_center_sem_cls_label"]
        edge_mask_all = targets["edge_mask"]
        edge_logits_all = outputs["edge_logits"]
        
        neighbour_indices_all = targets["neighbour_indices"]
        
        #centers_label = centers_label[..., :ngt]
        
        loss_edge_mask_all = 0.0
        loss_edge_dice_all = 0.0
        for b in range(batch_size):
            #print("*"*20)
            #print("points-loss")
            edge_mask = edge_mask_all[b].squeeze()
            edge_mask = edge_mask.float()
            edge_map = edge_logits_all[b].squeeze()
        
            edge_map_mask = (edge_map > 0).int()

            K = 10
            indice_sorted = neighbour_indices_all[b]
            edge_map_local = edge_map_mask[indice_sorted].sum(-1)
            edge_map_smooth = edge_map_mask * edge_map_local + (1 - edge_map_mask) * (K - edge_map_local)
            edge_map_outlier = edge_map_smooth < K / 2
            edge_map_weight = torch.ones((len(edge_map_mask)), dtype=torch.float32, device=edge_map.device)
            if self.weight_loss:
                edge_map_weight[edge_map_outlier] = 10.0
            else:
                edge_map_weight[edge_map_outlier] = 1.0
            
            loss_edge_mask = F.binary_cross_entropy_with_logits(
                edge_map, edge_mask, weight=edge_map_weight, pos_weight=torch.tensor(0.10, device=edge_map.device), reduction="mean"
            ) #weight=edge_map_weight
            loss_edge_mask_all += loss_edge_mask
            #loss_edge_masks.append(loss_edge_mask)

            edge_map = edge_map.sigmoid()
            numerator = 2 * (edge_map * edge_mask).sum(-1)
            denominator = edge_map.sum(-1) + edge_mask.sum(-1)
            loss_edge_dice = 1 - (numerator + 1) / (denominator + 1)
            loss_edge_dice_all += loss_edge_dice
            #loss_edge_dices.append(loss_edge_dice)
        
        loss_edge_mask_mean = loss_edge_mask_all / batch_size
        loss_edge_dice_mean = loss_edge_dice_all / batch_size

        
        return {
            "loss_edge_mask": loss_edge_mask_mean,
            "loss_edge_dice": loss_edge_dice_mean,
        }
    

    def loss_outlier(self, outputs, targets):
        # point_offset_dist is the L1 norm distance between predicted offset and ground truth offset for each point
        
        batch_size = targets["point_clouds"].shape[0]
        npoints = targets["point_clouds"].shape[1]

        #tgt_centers = targets["gt_plane_center_normalized"]
        #centers_label = targets["gt_center_sem_cls_label"]
        outlier_mask_all = targets["outlier_mask"]
        outlier_logits_all = outputs["outlier_logits"]
        
        neighbour_indices_all = targets["neighbour_indices"]
        
        #centers_label = centers_label[..., :ngt]
        
        loss_outlier_mask_all = 0.0
        loss_outlier_dice_all = 0.0
        for b in range(batch_size):
            #print("*"*20)
            #print("points-loss")
            outlier_mask = outlier_mask_all[b].squeeze()
            outlier_mask = outlier_mask.float()
            outlier_map = outlier_logits_all[b].squeeze()
        
            outlier_map_mask = (outlier_map > 0).int()

            K = 10
            indice_sorted = neighbour_indices_all[b]
            outlier_map_local = outlier_map_mask[indice_sorted].sum(-1)
            outlier_map_smooth = outlier_map_mask * outlier_map_local + (1 - outlier_map_mask) * (K - outlier_map_local)
            outlier_map_outlier = outlier_map_smooth < K / 2
            outlier_map_weight = torch.ones((len(outlier_map_mask)), dtype=torch.float32, device=outlier_map.device)
            if self.weight_loss:
                outlier_map_weight[outlier_map_outlier] = 10.0
            else:
                outlier_map_weight[outlier_map_outlier] = 1.0
            
            loss_outlier_mask = F.binary_cross_entropy_with_logits(
                outlier_map, outlier_mask, weight=outlier_map_weight, pos_weight=torch.tensor(0.10, device=outlier_map.device), reduction="mean"
            ) #weight=outlier_map_weight
            loss_outlier_mask_all += loss_outlier_mask
            #loss_outlier_masks.append(loss_outlier_mask)

            outlier_map = outlier_map.sigmoid()
            numerator = 2 * (outlier_map * outlier_mask).sum(-1)
            denominator = outlier_map.sum(-1) + outlier_mask.sum(-1)
            loss_outlier_dice = 1 - (numerator + 1) / (denominator + 1)
            loss_outlier_dice_all += loss_outlier_dice
            #loss_outlier_dices.append(loss_outlier_dice)
        
        loss_outlier_mask_mean = loss_outlier_mask_all / batch_size
        loss_outlier_dice_mean = loss_outlier_dice_all / batch_size

        
        return {
            "loss_outlier_mask": loss_outlier_mask_mean,
            "loss_outlier_dice": loss_outlier_dice_mean,
        }


    def forward(self, outputs, targets):
        losses = {}
        for k in self.loss_functions:
            loss_wt_key = k + "_weight"
            if (
                loss_wt_key in self.loss_weight_dict
                and self.loss_weight_dict[loss_wt_key] > 0
            ) or loss_wt_key not in self.loss_weight_dict:
                # only compute losses with loss_wt > 0
                # certain losses like cardinality are only logged and have no loss weight
                curr_loss = self.loss_functions[k](outputs, targets)
                losses.update(curr_loss)

        final_loss = 0
        for k in self.loss_weight_dict:
            if self.loss_weight_dict[k] > 0:
                losses[k.replace("_weight", "")] *= self.loss_weight_dict[k]
                final_loss += losses[k.replace("_weight", "")]
        return final_loss, losses
    
    


def build_criterion(args, dataset_config):
    matcher = Matcher(
        cost_class=args.matcher_cls_cost,
        cost_mask=args.matcher_mask_cost,
        cost_dice=args.matcher_dice_cost,
        mask_pred=args.mask_pred,
    )
    #center_loss_calculation
    loss_weight_dict_pl = {
        "loss_sem_cls_weight": args.loss_sem_cls_weight,
        "loss_mask_ce_weight": args.loss_mask_ce_weight,
        "loss_dice_weight": args.loss_dice_weight,
        "loss_plane_weight": args.loss_plane_weight,
        "loss_no_object_weight": args.loss_no_object_weight,
    }
    #"loss_center_dist_weight": args.loss_center_dist_weight,
    #"loss_center_angle_weight": args.loss_center_angle_weight,

    criterion_pl = SetCriterion_plane(matcher, dataset_config, loss_weight_dict_pl, args.mask_pred, args.weight_loss)
    
    if not args.outlier_pred:
        loss_weight_dict_pt = {
            "loss_edge_mask": args.loss_edge_mask_weight,
            "loss_edge_dice": args.loss_edge_dice_weight,
        }
    else:
        loss_weight_dict_pt = {
            "loss_edge_mask": args.loss_edge_mask_weight,
            "loss_edge_dice": args.loss_edge_dice_weight,
            "loss_outlier_mask": args.loss_outlier_mask_weight,
            "loss_outlier_dice": args.loss_outlier_dice_weight,
        }
    criterion_pt = SetCriterion_point(dataset_config, loss_weight_dict_pt, args.weight_loss, args.outlier_pred)

    return criterion_pt, criterion_pl
