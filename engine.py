# Copyright (c) Facebook, Inc. and its affiliates.
import torch
import datetime
import logging
import math
import time
import sys
import os
import numpy as np
from fvcore.nn import FlopCountAnalysis
from sklearn.neighbors import NearestNeighbors
import shutil
from scipy.spatial import cKDTree
#torch.set_printoptions(threshold=np.inf)
#torch.autograd.set_detect_anomaly(True)


from torch.distributed.distributed_c10d import reduce
from utils.misc import SmoothedValue
from utils.dist import (
    all_gather_dict,
    all_reduce_average,
    is_primary,
    reduce_dict,
    barrier,
)


# 计算模型的总参数量
def count_parameters(model):
    total_params = 0
    for param in model.parameters():
        total_params += param.numel()  # numel() 返回张量中元素的个数
    return total_params


def check_nan(tensor, message="Check point"):
    if torch.isnan(tensor).any():
        print(f"NaN detected at {message}")
        #raise ValueError(f"NaN detected at {message}")


def check_gradients(model, _name_):
    k = 0
    for name, param in model.named_parameters():
        if param.grad is not None:
            if torch.isnan(param.grad).any():
                print(_name_)
                print(f"NaN gradient at {name}")   
                k+=1
    if k > 0:
        raise ValueError(f"NaN gradient at {_name_}")




def compute_learning_rate(args, curr_epoch_normalized):
    assert curr_epoch_normalized <= 1.0 and curr_epoch_normalized >= 0.0
    if (
        curr_epoch_normalized <= (args.warm_lr_epochs / args.max_epoch)
        and args.warm_lr_epochs > 0
    ):
        # Linear Warmup
        curr_lr = args.warm_lr + curr_epoch_normalized * args.max_epoch * (
            (args.base_lr - args.warm_lr) / args.warm_lr_epochs
        )
    else:
        # Cosine Learning Rate Schedule
        curr_lr = args.final_lr + 0.5 * (args.base_lr - args.final_lr) * (
            1 + math.cos(math.pi * curr_epoch_normalized)
        )
    return curr_lr


def adjust_learning_rate(args, optimizer, curr_epoch):
    curr_lr = compute_learning_rate(args, curr_epoch)
    for param_group in optimizer.param_groups:
        param_group["lr"] = curr_lr
    return curr_lr



def train_one_epoch(
    args,
    curr_epoch,
    model,
    optimizer,
    criterion_pt,
    criterion_pl,
    dataset_config,
    dataset_loader,
    dataset_loader_test,
    logger,
    start_epoch_eval
):

    loss_calculator = True
    curr_iter = curr_epoch * len(dataset_loader)
    max_iters = args.max_epoch * len(dataset_loader)
    net_device = next(model.parameters()).device

    time_delta = SmoothedValue(window_size=10)
    loss_avg = SmoothedValue(window_size=10)
    #loss_center_dist_avg = 0
    #loss_center_angle_avg = 0
    loss_sem_cls_avg = 0
    # loss_mask_ce_avg = 0
    # loss_dice_avg = 0
    # loss_plane_avg = 0
    loss_mask_ce_initial_avg = 0
    loss_dice_initial_avg = 0
    loss_plane_initial_avg = 0
    loss_mask_ce_refined_avg = 0
    loss_dice_refined_avg = 0
    loss_plane_refined_avg = 0

    loss_edge_mask_avg = 0
    loss_edge_dice_avg = 0
    loss_outlier_mask_avg = 0
    loss_outlier_dice_avg = 0

 
    model.train()
    barrier()

    for batch_idx, batch_data_label in enumerate(dataset_loader):
        curr_time = time.time()
        curr_lr = adjust_learning_rate(args, optimizer, curr_iter / max_iters)
        for key in batch_data_label:
              if key != "scan_name":
                   batch_data_label[key] = batch_data_label[key].to(net_device)

        # Forward pass
        optimizer.zero_grad()
        inputs = {
            "point_clouds": batch_data_label["point_clouds"],
            "point_clouds_normalized": batch_data_label["point_clouds_normalized"],
            #"rg_center_normalized": batch_data_label["rg_center_normalized"],
            #"rg_center_present": batch_data_label["rg_center_present"],
            #"gt_rg_centers_present": batch_data_label["gt_rg_centers_present"],
            "point_cloud_dims_min": batch_data_label["point_cloud_dims_min"],
            "point_cloud_dims_max": batch_data_label["point_cloud_dims_max"],
            # "curr_epoch": curr_epoch,
            # "train": True,
        }



        #param, #FLOP
        # all_params = count_parameters(model)
        # print(all_params*4/1024/1024)
        # flops = FlopCountAnalysis(model, inputs)
        # print(flops.total()*4/1024/1024/1024)
        # assert 1==0, "2222222222222"
        
        '''
        if not args.use_center_proposal and not args.mask_pred:
            pt_outputs, pl_outputs = model(inputs)
        else:
        '''
        t1 = time.time()
        if args.edge_pred and not args.outlier_pred:
            edge_outputs, pl_outputs = model(inputs)
        elif args.edge_pred and args.outlier_pred:
            edge_outputs, outlier_outputs, pl_outputs = model(inputs)
        else:
            pl_outputs = model(inputs)
        t2 = time.time() - t1
        print("***************")
        print(t2)
        print("**************") 

        output_tensor = pl_outputs["outputs"]
        #检查forward
        for key, value in output_tensor.items():
            #print(key, value) 
            if key != "refined_mask_heatmaps":
                check_nan(value, "after forward pass")

        # Compute loss(point, plane)
        #print(pl_outputs["outputs"])
        #print(pl_outputs["outputs"]["mask_heatmaps"])
        
        
        loss_pl, loss_dict_pl, assignments = criterion_pl(pl_outputs, batch_data_label)
        if args.edge_pred and not args.outlier_pred:
            loss_pt, loss_dict_pt = criterion_pt(edge_outputs, batch_data_label)
        if args.edge_pred and args.outlier_pred:
            outputs = {}
            outputs.update(edge_outputs)
            outputs.update(outlier_outputs)
            loss_pt, loss_dict_pt = criterion_pt(outputs, batch_data_label)


        '''
        if not args.use_center_proposal and not args.mask_pred:
            loss_pt, loss_dict_pt = criterion_pt(pt_outputs, batch_data_label)
        '''

        #check_nan(loss_dict_pl["loss_center_dist"], "center_dist")
        #check_nan(loss_dict_pl["loss_center_angle"], "center_angle")
        #检查loss 有nan
        for key, value in loss_dict_pl.items():
            check_nan(value, key)
        if args.edge_pred:
            for key, value in loss_dict_pt.items():
                check_nan(value, key)   
        #print("iter_%d_loss: " % curr_iter)
        #print(loss)
        #print("--------------------------------------")
     
        loss_reduced_pl = all_reduce_average(loss_pl)
        loss_dict_reduced_pl = reduce_dict(loss_dict_pl)
        if args.edge_pred:
            loss_reduced_pt = all_reduce_average(loss_pt)
            loss_dict_reduced_pt = reduce_dict(loss_dict_pt)
        #print(loss_reduced)


        if not math.isfinite(loss_reduced_pl.item()):
            logging.info(f"pl_loss in not finite. Training will be stopped.")
            print("pl_loss in not finite. Training will be stopped.")
            sys.exit(1)
        
        #loss = loss.contiguous()
        #torch.autograd.set_detect_anomaly(True)
        #with torch.autograd.detect_anomaly():\

        if args.edge_pred:
            loss = loss_pt + loss_pl
        else:
            loss = loss_pl
        

        loss.backward()
        check_gradients(model, "after backward pass")
        if args.clip_gradient > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_gradient)
        

        optimizer.step()
        check_gradients(model, "after optimizer step")

        torch.cuda.empty_cache()
        time_delta.update(time.time() - curr_time)
        loss_avg.update(loss_reduced_pl.item())
      
  
        # logging
        if is_primary() and curr_iter % args.log_every == 0:
            mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
            eta_seconds = (max_iters - curr_iter) * time_delta.avg
            eta_str = str(datetime.timedelta(seconds=int(eta_seconds)))
            print("*"*20)
            print("scan_name")
            print(batch_data_label["scan_name"])
           
            # if args.mask_pred:
            #     print("pl: loss_mask_ce")
            #     print(loss_dict_pl["loss_mask_ce"])
            #     print("pl: loss_dice")
            #     print(loss_dict_pl["loss_dice"])

            if args.mask_pred:
                print("pl: loss_mask_ce_initial")
                print(loss_dict_pl["loss_mask_ce_initial"])
                print("pl: loss_dice_initial")
                print(loss_dict_pl["loss_dice_initial"])
                if "loss_mask_ce_refined" in loss_dict_pl:
                    print("pl: loss_mask_ce_refined")
                    print(loss_dict_pl["loss_mask_ce_refined"])
                    print("pl: loss_dice_refined")
                    print(loss_dict_pl["loss_dice_refined"])



            # if args.loss_plane_weight > 0:
            #     print("pl: loss_plane")
            #     print(loss_dict_pl["loss_plane"])
            if args.loss_plane_weight > 0:
                print("pl: loss_plane_initial")
                print(loss_dict_pl["loss_plane_initial"])
                if "loss_plane_refined" in loss_dict_pl:
                    print("pl: loss_plane_refined")
                    print(loss_dict_pl["loss_plane_refined"])



            #print("loss_normal")
            #print(loss_dict["loss_normal"])
            print("pl: loss_sem_cls")
            print(loss_dict_pl["loss_sem_cls"])
            print("pl: loss_cardinality")
            print(loss_dict_pl["loss_cardinality"])


            if args.edge_pred:
                print("*"*20)
                print("pt: loss_edge_mask")
                print(loss_dict_pt["loss_edge_mask"])
                print("pt: loss_edge_dice")
                print(loss_dict_pt["loss_edge_dice"])
            if args.outlier_pred:
                print("*"*20)
                print("pt: loss_outlier_mask")
                print(loss_dict_pt["loss_outlier_mask"])
                print("pt: loss_outlier_dice")
                print(loss_dict_pt["loss_outlier_dice"])

        
            print(
                f"Epoch [{curr_epoch}/{args.max_epoch}]; Iter [{curr_iter}/{max_iters}]; Loss {loss_avg.avg:0.2f}; LR {curr_lr:0.2e}; Iter time {time_delta.avg:0.2f}; ETA {eta_str}; Mem {mem_mb:0.2f}MB"
            )
            print("*"*20)  
            logger.log_scalars(loss_dict_reduced_pl, curr_iter, prefix="Train_details/")
            
            if args.edge_pred:
                logger.log_scalars(loss_dict_reduced_pt, curr_iter, prefix="Train_details/")

            train_dict = {}
            train_dict["lr"] = curr_lr
            train_dict["memory"] = mem_mb
            train_dict["loss"] = loss_avg.avg
            train_dict["batch_time"] = time_delta.avg
            logger.log_scalars(train_dict, curr_iter, prefix="Train/")
        
        curr_iter += 1

        # if args.mask_pred:
        #     loss_mask_ce_avg += loss_dict_pl["loss_mask_ce"]
        #     loss_dice_avg += loss_dict_pl["loss_dice"]

        # if args.loss_plane_weight:
        #     loss_plane_avg += loss_dict_pl["loss_plane"]

        if args.mask_pred:
            loss_mask_ce_initial_avg += loss_dict_pl["loss_mask_ce_initial"]
            loss_dice_initial_avg += loss_dict_pl["loss_dice_initial"]
            if "loss_mask_ce_refined" in loss_dict_pl:
                loss_mask_ce_refined_avg += loss_dict_pl["loss_mask_ce_refined"]
                loss_dice_refined_avg += loss_dict_pl["loss_dice_refined"]

        if args.loss_plane_weight:
            loss_plane_initial_avg += loss_dict_pl["loss_plane_initial"]
            if "loss_plane_refined" in loss_dict_pl:
                loss_plane_refined_avg += loss_dict_pl["loss_plane_refined"]

        loss_sem_cls_avg += loss_dict_pl["loss_sem_cls"]

        if args.edge_pred:
            loss_edge_mask_avg += loss_dict_pt["loss_edge_mask"]
            loss_edge_dice_avg += loss_dict_pt["loss_edge_dice"]
        if args.outlier_pred:
            loss_outlier_mask_avg += loss_dict_pt["loss_outlier_mask"]
            loss_outlier_dice_avg += loss_dict_pt["loss_outlier_dice"]


        #print("dataset_loader")
        #print(len(dataset_loader))
        
        if is_primary() and curr_iter % len(dataset_loader) == 0:   #args.log_every_epoch
            print("="*20)
            
            if args.edge_pred:
                print("loss_edge_mask_avg")
                print(loss_edge_mask_avg / len(dataset_loader))
                print("loss_edge_dice_avg")
                print(loss_edge_dice_avg / len(dataset_loader))
                print("="*20)
            if args.outlier_pred:
                print("loss_outlier_mask_avg")
                print(loss_outlier_mask_avg / len(dataset_loader))
                print("loss_outlier_dice_avg")
                print(loss_outlier_dice_avg / len(dataset_loader))
                print("="*20)
            
            
            #print("loss_center_dist_avg")
            #print(loss_center_dist_avg / len(dataset_loader))
            #print("loss_center_angle_avg")
            #print(loss_center_angle_avg / len(dataset_loader))
            
            # if args.mask_pred:
            #     print("loss_mask_ce_avg")
            #     print(loss_mask_ce_avg / len(dataset_loader))
            #     print("loss_dice_avg")
            #     print(loss_dice_avg / len(dataset_loader))

            # if args.loss_plane_weight > 0:
            #     print("loss_plane")
            #     print(loss_plane_avg / len(dataset_loader))
            if args.mask_pred:
                print("loss_mask_ce_initial_avg")
                print(loss_mask_ce_initial_avg / len(dataset_loader))
                print("loss_dice_initial_avg")
                print(loss_dice_initial_avg / len(dataset_loader))
                if "loss_mask_ce_refined" in loss_dict_pl:
                    print("loss_mask_ce_refined_avg")
                    print(loss_mask_ce_refined_avg / len(dataset_loader))
                    print("loss_dice_refined_avg")
                    print(loss_dice_refined_avg / len(dataset_loader))


            if args.loss_plane_weight > 0:
                print("loss_plane_initial")
                print(loss_plane_initial_avg / len(dataset_loader))
                if "loss_plane_refined" in loss_dict_pl:
                    print(loss_plane_refined_avg / len(dataset_loader))

            print("loss_sem_cls_avg")
            print(loss_sem_cls_avg / len(dataset_loader))
            
            train_avg_dict = {}
            #train_avg_dict["loss_center_dist_avg"] = loss_center_dist_avg / len(dataset_loader)
            #train_avg_dict["loss_center_angle_avg"] = loss_center_angle_avg / len(dataset_loader)
            if args.mask_pred:
                train_avg_dict["loss_mask_ce_initial_avg"] = loss_mask_ce_initial_avg / len(dataset_loader)
                train_avg_dict["loss_dice_initial_avg"] = loss_dice_initial_avg / len(dataset_loader)
                if "loss_mask_ce_refined" in loss_dict_pl:
                    train_avg_dict["loss_mask_ce_refined_avg"] = loss_mask_ce_refined_avg / len(dataset_loader)
                    train_avg_dict["loss_dice_refeined_avg"] = loss_dice_refined_avg / len(dataset_loader)

            
            if args.loss_plane_weight:
                train_avg_dict["loss_plane_initial_avg"] = loss_plane_initial_avg / len(dataset_loader)
                if "loss_plane_initial" in loss_dict_pl:
                    train_avg_dict["loss_plane_refined_avg"] = loss_plane_refined_avg / len(dataset_loader)
                
            train_avg_dict["loss_sem_cls_avg"] = loss_sem_cls_avg / len(dataset_loader)

            if args.edge_pred:
                train_avg_dict["loss_edge_mask_avg"] = loss_edge_mask_avg / len(dataset_loader)
                train_avg_dict["loss_edge_dice_avg"] = loss_edge_dice_avg / len(dataset_loader)
            if args.outlier_pred:
                train_avg_dict["loss_outlier_mask_avg"] = loss_outlier_mask_avg / len(dataset_loader)
                train_avg_dict["loss_outlier_dice_avg"] = loss_outlier_dice_avg / len(dataset_loader)

            logger.log_scalars(train_avg_dict, curr_epoch, prefix="Train_avg/")
        
        barrier()

    return loss_calculator




@torch.no_grad()
def evaluate_pl(
    args,
    curr_epoch,
    model,
    criterion_pt,
    criterion_pl,
    dataset_config,
    dataset_loader,
    logger,
    curr_train_iter,
):

    plane_calculator = False
    curr_iter = 0
    #max_iters = 300
    net_device = next(model.parameters()).device
    num_batches = len(dataset_loader)

    time_delta = SmoothedValue(window_size=10)
    loss_pl_avg = SmoothedValue(window_size=10)
    #loss_center_dist_avg = 0
    #loss_center_angle_avg = 0
    # loss_mask_ce_avg = 0
    # loss_dice_avg = 0
    # loss_plane_avg = 0
    loss_mask_ce_initial_avg = 0
    loss_dice_initial_avg = 0
    loss_plane_initial_avg = 0
    loss_mask_ce_refined_avg = 0
    loss_dice_refined_avg = 0
    loss_plane_refined_avg = 0

    loss_edge_mask_avg = 0
    loss_edge_dice_avg = 0
    loss_outlier_mask_avg = 0
    loss_outlier_dice_avg = 0
    loss_sem_cls_avg = 0



    model.eval()
    barrier()
    epoch_str = f"[{curr_epoch}/{args.max_epoch}]" if curr_epoch > 0 else ""
    
    
    k_num_wrong_more = 0
    wrong_more_name = []
    k_num_wrong_less = 0
    wrong_less_name = []

    c_avg = 0
    c_avg_right = 0
    k_label_right = 0
    label_right_name = []

    mean_cov = []
    mean_w_cov = []
    mean_prec = []
    mean_rec = []
    mean_O_seg = []
    mean_U_seg = []
    # mean_cov_edge = []
    # mean_wcov_edge = []
    mean_Edge_acc = []
    
    for batch_idx, batch_data_label in enumerate(dataset_loader):
        curr_time = time.time()
        #curr_lr = adjust_learning_rate(args, optimizer, curr_iter / max_iters)
        for key in batch_data_label:
            if key != "scan_name":
                batch_data_label[key] = batch_data_label[key].to(net_device)
        
        #optimizer.zero_grad()
        inputs = {
            "point_clouds": batch_data_label["point_clouds"],
            "point_clouds_normalized": batch_data_label["point_clouds_normalized"],
            #"rg_center_normalized": batch_data_label["rg_center_normalized"],
            #"rg_center_present": batch_data_label["rg_center_present"],
            #"rg_centers_normalized": batch_data_label["rg_centers_normalized"],
            #"gt_rg_centers_present": batch_data_label["gt_rg_centers_present"],
            "point_cloud_dims_min": batch_data_label["point_cloud_dims_min"],
            "point_cloud_dims_max": batch_data_label["point_cloud_dims_max"],
        }
        
        
        if args.edge_pred and not args.outlier_pred:
            edge_outputs, pl_outputs = model(inputs)
        elif args.edge_pred and args.outlier_pred:
            edge_outputs, outlier_outputs, pl_outputs = model(inputs)
        else:
            pl_outputs = model(inputs)
        
        loss_pl, loss_dict_pl, assignments = criterion_pl(pl_outputs, batch_data_label)
        if args.edge_pred and not args.outlier_pred:
            loss_pt, loss_dict_pt = criterion_pt(edge_outputs, batch_data_label)
        elif args.edge_pred and args.outlier_pred:
            outputs = {}
            outputs.update(edge_outputs)
            outputs.update(outlier_outputs)
            loss_pt, loss_dict_pt = criterion_pt(outputs, batch_data_label)

        loss_str = ""
        loss_reduced_pl = all_reduce_average(loss_pl)
        loss_dict_reduced_pl = reduce_dict(loss_dict_pl)
        if args.edge_pred:
            loss_reduced_pt = all_reduce_average(loss_pt)
            loss_dict_reduced_pt = reduce_dict(loss_dict_pt)
        loss_pl_avg.update(loss_reduced_pl.item())
        loss_str = f"Loss {loss_pl_avg.avg:0.2f};"
        
        #loss.requires_grad_(True)
        #print(loss)
  

        # print("assignments[assignments].size()")
        # print(assignments["assignments"])
        # #print(assignments["assignments"].shape())
        # print(assignments["assignments"][0][0])
        # print(assignments["assignments"][0][1])
        assign_pred = assignments["assignments"][0][0].cpu().numpy()
        assign_tgts = assignments["assignments"][0][1].cpu().numpy()
        # print(assign_pred)
        # print(assign_tgts)
        # length = len(assign_tgts)
        #res_center = np.zeros((length, 3), dtype=np.float32)
        #res_angle = np.zeros((length, 2), dtype=np.float32)

        if args.test_only or args.val_only:
            #pc_norm = inputs["point_clouds_normalized"].cpu().numpy().squeeze()
            #np.savetxt(os.path.join(args.plane_result_dir, "".join(batch_data_label["scan_name"])) + '.txt', pc_norm, fmt='%.6f')

            outputs = pl_outputs["outputs"]
        
            outputs_sem_cls = outputs["sem_cls_logits"][0]
            #outputs_center = outputs["center_normalized"][0].cpu().numpy()
            #outputs_mask_heatmaps = outputs["mask_heatmaps"][0].sigmoid().cpu().numpy()
            if outputs["refined_mask_heatmaps"] is not None:
                outputs_mask_heatmaps = outputs["refined_mask_heatmaps"][0].sigmoid().cpu().numpy()
            else:
                outputs_mask_heatmaps = outputs["initial_mask_heatmaps"][0].sigmoid().cpu().numpy()
            

            prop_cls = torch.sigmoid(outputs_sem_cls)
            prop_cls = prop_cls.cpu().numpy()
            
            # print(prop_cls)
            #print(prop_val)        
 
            plane_id = []
            
            for i, itm in enumerate(prop_cls):
                value = itm
                if value > 0.5:
                    plane_id.append(i)
                
            print(plane_id)     

            #assert 1==0, '111111111111'  
            
            # if len(plane_id) > len(assign_tgts):
            #     k_num_wrong_more += 1
            #     wrong_more_name.append(batch_data_label["scan_name"])
            
            # if len(plane_id) < len(assign_tgts):
            #     k_num_wrong_less += 1
            #     wrong_less_name.append(batch_data_label["scan_name"])
            
           
            print("---------------------------------")
            print("".join(batch_data_label["scan_name"]))
            fname = "".join(batch_data_label["scan_name"])
            

            gt_mask = batch_data_label["point_clouds_normalized"].squeeze().cpu().numpy() #np.loadtxt("roofpc3d/scans_test/" + fname + ".txt")[:, :4]
            point_cloud = gt_mask[:, :3] #torch.from_numpy(gt_mask[:, :3]).to('cuda')
            gt_coor_raw = batch_data_label["point_clouds"].squeeze().cpu().numpy() 
            point_cloud_raw = gt_coor_raw[:, :3]
            base_path = "plane_mask_results_" + args.dataset_name + "/"
            print(base_path)
            if not os.path.exists(base_path):
                os.makedirs(base_path)
            # assert 1==0

            for i in range(len(plane_id)):
                instance_id = plane_id[i]
                mask_heatmaps = outputs_mask_heatmaps[:, instance_id] > 0.5
                gt_mask = gt_mask.reshape(len(gt_mask), -1)
                pred_coor_mask_full = np.hstack((point_cloud_raw, gt_mask[:, :4], np.zeros((len(gt_mask), 1))))
                pred_coor_mask_full[mask_heatmaps, -1] = 1.0

                pred_mask_full_path = os.path.join(base_path, 'pred_heatmaps')
                if not os.path.exists(pred_mask_full_path):
                    os.makedirs(pred_mask_full_path)
                if args.test_only:
                    np.savetxt(
                        f"{pred_mask_full_path}/{fname}_mask_full_{i}.txt",
                        pred_coor_mask_full,
                        fmt="%.5f",
                    )

            # assert 1==0, '000000000000' 



            if args.mask_pred:
                if len(plane_id) > 0:
                    plane_id = np.array(plane_id)
                    mask_heatmaps = outputs_mask_heatmaps[:, plane_id]
                    #np.savetxt(os.path.join(args.mask_heatmaps_result_dir, fname) + "_heatmaps.txt", mask_heatmaps, fmt='%.7f')
                
                    mask_full = np.zeros((len(mask_heatmaps), 1), dtype=np.float32)
                    for point_id in range(len(mask_heatmaps)):
                        max_score = 0.0
                        max_id = 0.0
                        for instance_id in range(len(plane_id)):
                            # ins_score = prop_cls[instance_id] 
                            hea_score = mask_heatmaps[:, instance_id]

                            #mask = pred_masks[:, instance_id].astype("uint8")
                            #if mask[point_id] == 1:
                            score = hea_score[point_id] #* ins_score

                            if score > max_score:
                                max_score = score
                                max_id = instance_id + 1 
                            else:
                                continue

                        mask_full[point_id][0] = float(max_id)
            
                    mask_full -= 1.0
        
                
                    gt_mask = gt_mask.reshape(len(gt_mask), -1)
                    pred_coor_mask_full = np.hstack((point_cloud_raw, gt_mask[:, :4], mask_full))
                    #print(fname)
                    #assert 1==0, 'fname'
                    pred_insnum, edge_valid, m_cov, m_wcov, prec, rec, O_seg, U_seg, Edge_acc, copy = eval_process(pred_coor_mask_full)

                    if pred_insnum > 1 and edge_valid:
                        mean_cov.append(m_cov)
                        mean_w_cov.append(m_wcov)
                        mean_prec.append(prec)
                        mean_rec.append(rec)
                        mean_O_seg.append(O_seg)
                        mean_U_seg.append(U_seg)
                        # mean_cov_edge.append(mcov_edge)
                        # mean_wcov_edge.append(mwcov_edge)
                        mean_Edge_acc.append(Edge_acc)
                    
                    pred_mask_full_path = os.path.join(base_path, "pred_mask_full")
                    if not os.path.exists(pred_mask_full_path):
                        os.makedirs(pred_mask_full_path)
                    
                    if args.test_only:
                        np.savetxt(
                            f"{pred_mask_full_path}/{fname}_mask_full.txt",
                            pred_coor_mask_full,
                            fmt="%.5f",
                        )
                    
                    # if copy:
                    #     #shutil.copy('building3d/scans/' + fname +'.txt', 'building3d/0.80/' + fname + '.txt')
                    #     shutil.copy(f"{pred_mask_full_path}/{fname}_mask_full.txt", 'building3d/pred_under_0.8/' + fname + '_mask_full.txt')
                    #     with open ('building3d/bad_scan_0.8.txt', 'a+') as f:
                    #         f.write(str(fname))
                    #         f.write("\n")
                    #     f.close()

            
            if args.edge_pred:
                edge_mask = (edge_outputs["edge_prob"] > 0.5).int().cpu().numpy()
                edge_mask = edge_mask.reshape(len(point_cloud), -1)
                edge_label = gt_mask[:, -2].reshape(len(point_cloud), -1)

                edge_pred_res = np.hstack((point_cloud_raw, point_cloud, edge_label, edge_mask))
                pred_edge_path = os.path.join(base_path, "pred_edge")
                if not os.path.exists(pred_edge_path):
                    os.makedirs(pred_edge_path)
                if args.test_only:
                    np.savetxt(
                        f"{pred_edge_path}/{fname}_edge_pred.txt",
                        edge_pred_res,
                        fmt="%.5f",
                    )

            if args.outlier_pred:
                outlier_mask = (outlier_outputs["outlier_prob"] > 0.5).int().cpu().numpy()
                outlier_mask = outlier_mask.reshape(len(point_cloud), -1)
                outlier_label = gt_mask[:, -1].reshape(len(point_cloud), -1)

                outlier_pred_res = np.hstack((point_cloud_raw, point_cloud, outlier_label, outlier_mask))
                pred_outlier_path = os.path.join(base_path, "pred_outlier")
                if not os.path.exists(pred_outlier_path):
                    os.makedirs(pred_outlier_path)
                if args.test_only:
                    np.savetxt(
                        f"{pred_outlier_path}/{fname}_outlier_pred.txt",
                        outlier_pred_res,
                        fmt="%.5f",
                    )

            print("---------------------------------")


         
            
        # Compute loss

        time_delta.update(time.time() - curr_time)
        if is_primary() and curr_iter % args.log_every == 0:    
            mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
            print("*"*20)
            #print("loss_center_dist")
            #print(loss_dict["loss_center_dist"])
            #print("loss_center_angle")
            #print(loss_dict["loss_center_angle"])

            # if args.mask_pred:
            #     print("loss_mask_ce")
            #     print(loss_dict_pl["loss_mask_ce"])
            #     print("loss_dice")
            #     print(loss_dict_pl["loss_dice"])

            # if args.loss_plane_weight > 0:
            #     print("loss_plane")
            #     print(loss_dict_pl["loss_plane"])

            if args.mask_pred:
                print("pl: loss_mask_ce_initial")
                print(loss_dict_pl["loss_mask_ce_initial"])
                print("pl: loss_dice_initial")
                print(loss_dict_pl["loss_dice_initial"])
                if "loss_mask_ce_refined" in loss_dict_pl:
                    print("pl: loss_mask_ce_refined")
                    print(loss_dict_pl["loss_mask_ce_refined"])
                    print("pl: loss_dice_refined")
                    print(loss_dict_pl["loss_dice_refined"])


            if args.loss_plane_weight > 0:
                print("pl: loss_plane_initial")
                print(loss_dict_pl["loss_plane_initial"])
                if "loss_plane_refined" in loss_dict_pl:
                    print("pl: loss_plane_refined")
                    print(loss_dict_pl["loss_plane_refined"])

            if args.edge_pred:
                print("loss_edge_mask")
                print(loss_dict_pt["loss_edge_mask"])
                print("loss_edge_dice")
                print(loss_dict_pt["loss_edge_dice"])
            if args.outlier_pred:
                print("loss_outlier_mask")
                print(loss_dict_pt["loss_outlier_mask"])
                print("loss_outlier_dice")
                print(loss_dict_pt["loss_outlier_dice"])
            

            print("loss_sem_cls")
            print(loss_dict_pl["loss_sem_cls"])

            print(
                f"Evaluate {epoch_str}; Batch [{curr_iter}/{num_batches}]; {loss_str} Iter time {time_delta.avg:0.2f}; Mem {mem_mb:0.2f}MB"
            )
            print("*"*20)
            

            #if args.test_only is not True:


        curr_iter += 1
        
        #Val/Test 的 loss_avg
        #loss_normal_avg += loss_dict["loss_normal"]
        #loss_center_dist_avg += loss_dict["loss_center_dist"]
        #loss_center_angle_avg += loss_dict["loss_center_angle"]
        if args.mask_pred:
            loss_mask_ce_initial_avg += loss_dict_pl["loss_mask_ce_initial"]
            loss_dice_initial_avg += loss_dict_pl["loss_dice_initial"]
            if "loss_mask_ce_refined" in loss_dict_pl:
                loss_mask_ce_refined_avg += loss_dict_pl["loss_mask_ce_refined"]
                loss_dice_refined_avg += loss_dict_pl["loss_dice_refined"] 

        if args.loss_plane_weight > 0:
            loss_plane_initial_avg += loss_dict_pl["loss_plane_initial"]
            if "loss_plane_refined" in loss_dict_pl:
                loss_plane_refined_avg += loss_dict_pl["loss_plane_refined"]



        if args.edge_pred:
            loss_edge_mask_avg += loss_dict_pt["loss_edge_mask"]
            loss_edge_dice_avg += loss_dict_pt["loss_edge_dice"]
        if args.outlier_pred:
            loss_outlier_mask_avg += loss_dict_pt["loss_outlier_mask"]
            loss_outlier_dice_avg += loss_dict_pt["loss_outlier_dice"]

        loss_sem_cls_avg += loss_dict_pl["loss_sem_cls"]

   
        if is_primary() and curr_iter % len(dataset_loader) == 0:
            print("="*20)
            #print("loss_center_dist_avg: %.5f" % (loss_center_dist_avg / len(dataset_loader)))
            #print("loss_center_angle_avg: %.5f" % (loss_center_angle_avg / len(dataset_loader)))
            if args.mask_pred:
                print("loss_mask_ce_initial_avg: %.5f" % (loss_mask_ce_initial_avg / len(dataset_loader)))
                print("loss_dice_initial_avg: %.5f" % (loss_dice_initial_avg / len(dataset_loader)))
                if "loss_mask_ce_refined" in loss_dict_pl:
                    print("loss_mask_ce_refined_avg: %.5f" % (loss_mask_ce_refined_avg / len(dataset_loader)))
                    print("loss_dice_refined_avg: %.5f" % (loss_dice_refined_avg / len(dataset_loader)))



            if args.loss_plane_weight > 0:
                print("loss_plane_initial_avg: %.5f" % (loss_plane_initial_avg / len(dataset_loader)))
                if "loss_plane_refined" in loss_dict_pl:
                    print("loss_plane_refined_avg: %.5f" % (loss_plane_refined_avg / len(dataset_loader)))


            if args.edge_pred:
                print("loss_edge_mask_avg: %.5f" % (loss_edge_mask_avg / len(dataset_loader)))
                print("loss_edge_dice_avg: %.5f" % (loss_edge_dice_avg / len(dataset_loader)))
            if args.outlier_pred:
                print("loss_outlier_mask_avg: %.5f" % (loss_outlier_mask_avg / len(dataset_loader)))
                print("loss_outlier_dice_avg: %.5f" % (loss_outlier_dice_avg / len(dataset_loader)))
            
            

            print("loss_sem_cls_avg: %.5f" % (loss_sem_cls_avg / len(dataset_loader)))
                                    

        barrier()

    
    if args.val_only:
        
        curr_best_val = np.loadtxt(args.checkpoint_dir + "/best_val.txt")

        m_Cov = sum(mean_cov) / len(mean_cov)
        m_wCov = sum(mean_w_cov) / len(mean_w_cov)
        m_ins_prec = sum(mean_prec) / len(mean_prec)
        m_ins_rec = sum(mean_rec) / len(mean_rec)
        m_O_seg = sum(mean_O_seg) / len(mean_O_seg)
        m_U_seg = sum(mean_U_seg) / len(mean_U_seg)
        # m_Cov_edge = sum(mean_cov_edge) / len(mean_cov_edge)
        # m_WCov_edge = sum(mean_wcov_edge) / len(mean_wcov_edge)
        m_Edge_acc = sum(mean_Edge_acc) / len(mean_Edge_acc)
        
        print('m_cov ///// m_wcov ////// ins_prec ///// ins_rec ///// O_seg ///// U_seg ///// m_Edge_acc')
        print('%f %f %f %f %f %f %f' % (m_Cov, m_wCov, m_ins_prec, m_ins_rec, m_O_seg, m_U_seg, m_Edge_acc))
        print('length')
        print(len(mean_cov))

        if curr_best_val[0] < m_Cov:
            plane_calculator = True
            np.savetxt(args.checkpoint_dir + "/best_val.txt", np.array((m_Cov, m_wCov, m_ins_prec, m_ins_rec, m_O_seg, m_U_seg, m_Edge_acc, curr_epoch)).reshape(1, -1), fmt='%.7f')
            if m_Cov > 0.80:
                np.savetxt(args.checkpoint_dir + "/best_val_"+ str(curr_epoch) +".txt", np.array((m_Cov, m_wCov, m_ins_prec, m_ins_rec, m_O_seg, m_U_seg, m_Edge_acc, curr_epoch)).reshape(1, -1), fmt='%.7f')
        else:
            if m_Cov > 0.80:
                np.savetxt(args.checkpoint_dir + "/best_val_"+ str(curr_epoch) +".txt", np.array((m_Cov, m_wCov, m_ins_prec, m_ins_rec, m_O_seg, m_U_seg, m_Edge_acc, curr_epoch)).reshape(1, -1), fmt='%.7f')
        
        start_epoch_in_eval = False
        if m_Cov > 0.91:
            start_epoch_in_eval = True    

    
    if args.test_only:
        m_Cov = sum(mean_cov) / len(mean_cov)
        m_wCov = sum(mean_w_cov) / len(mean_w_cov)
        m_ins_prec = sum(mean_prec) / len(mean_prec)
        m_ins_rec = sum(mean_rec) / len(mean_rec)
        m_O_seg = sum(mean_O_seg) / len(mean_O_seg)
        m_U_seg = sum(mean_U_seg) / len(mean_U_seg)
        # m_Cov_edge = sum(mean_cov_edge) / len(mean_cov_edge)
        # m_WCov_edge = sum(mean_wcov_edge) / len(mean_wcov_edge)
        m_Edge_acc = sum(mean_Edge_acc) / len(mean_Edge_acc)
        # m_Cov_edge = 0
        # m_WCov_edge = 0      
        
        print('m_cov ///// m_wcov ////// ins_prec ///// ins_rec ///// O_seg ///// U_seg ///// m_Edge_acc')
        print('%f %f %f %f %f %f %f' % (m_Cov, m_wCov, m_ins_prec, m_ins_rec, m_O_seg, m_U_seg, m_Edge_acc))
        print('length')
        print(len(mean_cov))
    


    return plane_calculator



def eval_process(pred_coor_mask_full): #bias_path, result_file
    '''
    id = result_file.split('/')[-1].split('\\')[-1]
    id = id[:-4]
    with open(result_file, 'r') as f:
        pt_label_pred = f.readlines()#[:-1]
        if len(pt_label_pred) == 0:
            print('%s is EMPTY!!!!!!' %id)

        for line in range(len(pt_label_pred)):
            lines = pt_label_pred[line]
            lines.strip()
            pt_label_pred[line] = [float(x) for x in lines.split()]
    '''
    ptnum = len(pred_coor_mask_full)
    #pt_label_pred = np.array(pt_label_pred)
    #print(pt_label_pred)
    if ptnum ==  0 :
        print(id)
    points = pred_coor_mask_full[:, :3]  #(N, 3)
    ins_label = pred_coor_mask_full[:, -2]  #(N)
    ins_pred = pred_coor_mask_full[:, -1]  #(N)
    noise_num = 0
    for n_num in range(len(ins_pred)):
        if ins_pred[n_num] == -1:
            noise_num += 1

    #########################ins-bias###################################
    ins_pred_num = int(ins_pred.max()) + 1
    pred_noisenum = 0
    for i in range(len(ins_pred)):
        if ins_pred[i] == -1:
            ins_pred[i] = ins_pred_num
            pred_noisenum += 1
    pred_insnum = int(ins_pred.max()) + 1
    pred_ins = []
    for n in range(pred_insnum):
        pred_ins_ = []
        for i in range(len(ins_pred)):
            if ins_pred[i] == n:
                pred_ins_.append(i)
        if len(pred_ins_) > 50:
            pred_ins.append(pred_ins_)
    pred_ins_num = len(pred_ins)

    ins_label_num = int(ins_label.max()) + 1
    for i in range(len(ins_label)):
        if ins_label[i] == -1:
            ins_label[i] = ins_label_num
    label_insnum = int(ins_label.max()) + 1
    label_ins = []
    for n in range(label_insnum):
        label_ins_ = []
        for i in range(len(ins_label)):
            if ins_label[i] == n:
                label_ins_.append(i)
        label_ins.append(label_ins_)
    # print("test point")

    ####### instance-level mucov & mwcov #######
    sum_cov = 0
    mean_cov = 0
    mean_weighted_cov = 0
    num_gt_point = 0
    num_pr_point = 0
    for ip, ins_pr in enumerate(pred_ins):
        num_ins_pr_point = len(ins_pr)
        num_pr_point += num_ins_pr_point

    gt_k = 0
    for ig, ins_gt in enumerate(label_ins):
        ovmax = 0.
        num_ins_gt_point = len(ins_gt)
        if num_ins_gt_point > 0:
            num_gt_point += num_ins_gt_point
            gt_k += 1
        for ip, ins_pr in enumerate(pred_ins):
            union = list(set(ins_gt).union(set(ins_pr)))
            intersect = list(set(ins_gt).intersection((set(ins_pr))))
            iou = float(len(intersect)) / len(union)

            if iou > ovmax:
                ovmax = iou
                ipmax = ip

        if num_ins_gt_point > 0:
            sum_cov += ovmax
            mean_weighted_cov += ovmax * num_ins_gt_point

    if len(label_ins) != 0:
        mean_cov = sum_cov / gt_k    #len(label_ins)
        mean_weighted_cov /= num_gt_point

    ######### instance-level ins_prec ins_rec ##########
    tps = 0
    fps = 0
    at = 0.5
    tp = [0.] * len(pred_ins)
    fp = [0.] * len(pred_ins)
    gtflag = np.zeros(len(label_ins))
    total_gt_ins = len(label_ins)

    for ip, ins_pr in enumerate(pred_ins):
        ovmax = -1.

        for ig, ins_gt in enumerate(label_ins):
            union = list(set(ins_gt).union(set(ins_pr)))
            intersect = list(set(ins_gt).intersection((set(ins_pr))))
            iou = float(len(intersect)) / len(union)

            if iou > ovmax:
                ovmax = iou
                igmax = ig

        if ovmax >= at:
            tp[ip] = 1
        else:
            fp[ip] = 1
    tps = sum(tp)
    fps = sum(fp)

    prec = tps / (tps + fps)
    rec = tps / total_gt_ins
    # print("mean_cov:%f, mean_wcov:%f, ins_prec:%f, ins_rec:%f" %(mean_cov, mean_weighted_cov, prec, rec))
    copy = False
    if mean_cov < 0.80:
        copy=True
    
    ##############################################
    ### Over_segmentation {O_seg}
    ##############################################

    N_gt_cross = 0
    N_gt = 0
    for ig, ins_gt in enumerate(label_ins):
        ovmax = 0.
        num_ins_gt_point = len(ins_gt)
        if num_ins_gt_point > 0:
            # num_gt_point += num_ins_gt_point
            N_gt += 1

        N_overlap = 0
        for ip, ins_pr in enumerate(pred_ins):
            union = list(set(ins_gt).union(set(ins_pr)))
            intersect = list(set(ins_gt).intersection((set(ins_pr))))
            # iou = float(len(intersect)) / len(union)
            if len(ins_pr) > 0:
                iou = float(len(intersect)) / len(ins_pr)
            else:
                iou = 0.0
            if iou > 0.1:
                N_overlap += 1   

        if N_overlap > 1:
            N_gt_cross += 1

    if len(label_ins) != 0:
        O_seg = N_gt_cross / N_gt    #len(label_ins)
    
    ##############################################
    ### Under_segmentation {U_seg}
    ##############################################
    N_pred_cross = 0
    N_pred = 0
    for ig, ins_pr in enumerate(pred_ins):
        ovmax = 0.
        num_ins_pr_point = len(ins_pr)
        if num_ins_pr_point > 0:
            # num_gt_point += num_ins_gt_point
            N_pred += 1

        N_overlap = 0
        for ip, ins_gt in enumerate(label_ins):
            union = list(set(ins_gt).union(set(ins_pr)))
            intersect = list(set(ins_gt).intersection((set(ins_pr))))
            # iou = float(len(intersect)) / len(union)
            if len(ins_gt) > 0:
                iou = float(len(intersect)) / len(ins_gt)
            else:
                iou = 0.0

            if iou > 0.1:
                N_overlap += 1   

        if N_overlap > 1:
            N_pred_cross += 1

    if len(pred_ins) != 0:
        U_seg = N_pred_cross / N_pred    #len(label_ins)
    
    ###########################################
    ### Edge Accuracy
    ###########################################
    points_all = pred_coor_mask_full
    K = 15
    tree = cKDTree(points_all[:, :3])
    distances, indices = tree.query(points_all[:, :3], k=K+1)
    edge_label = np.ones((len(points_all), 1), dtype=np.float32)

    for i in range(len(points_all)):
        #distances, indices = tree.query(points[i], k=k + 1)
        #edge_label = np.ones((len(points), 1), dtype=np.float32)
        # print(points)
        p_l = points_all[indices[i, 0], 3]
        n_l = points_all[indices[i, 1:], 3]

        num = 0
        for j in range(K):
            if n_l[j] != p_l:
                num += 1

        if num > (K / 2):
            edge_label[i, 0] = 0.0
    
    indice = edge_label[:, 0] == 0.0
    edge_points = points_all[indice, :]

    ptnum = len(edge_points)
    #pt_label_pred = np.array(pt_label_pred)
    #print(pt_label_pred)
    if ptnum == 0:
        print(id)
    points = edge_points[:, :3]  #(N, 3)
    ins_label_edge = edge_points[:, -2]  #(N)
    ins_pred_edge = edge_points[:, -1]  #(N)
    noise_num = 0
    for n_num in range(len(ins_pred_edge)):
        if ins_pred_edge[n_num] == -1:
            noise_num += 1

    #########################ins-bias###################################
    # print(ins_pred_edge)
    edge_valid = True
    if len(ins_pred_edge)==0:
        edge_valid = False
        return pred_ins_num, edge_valid, mean_cov, mean_weighted_cov, prec, rec, O_seg, U_seg, None, copy
    ins_pred_edge_num = int(ins_pred_edge.max()) + 1
    pred_noisenum = 0
    for i in range(len(ins_pred_edge)):
        if ins_pred_edge[i] == -1:
            ins_pred_edge[i] = ins_pred_edge_num
            pred_noisenum += 1
    pred_insnum = int(ins_pred_edge.max()) + 1
    pred_ins = []
    for n in range(pred_insnum):
        pred_ins_ = []
        for i in range(len(ins_pred_edge)):
            if ins_pred_edge[i] == n:
                pred_ins_.append(i)
        if len(pred_ins_) > 5:
            pred_ins.append(pred_ins_)
    pred_ins_num = len(pred_ins)

    ins_label_edge_num = int(ins_label_edge.max()) + 1
    for i in range(len(ins_label_edge)):
        if ins_label_edge[i] == -1:
            ins_label_edge[i] = ins_label_edge_num
    label_insnum = int(ins_label_edge.max()) + 1
    label_ins = []
    for n in range(label_insnum):
        label_ins_ = []
        for i in range(len(ins_label_edge)):
            if ins_label_edge[i] == n:
                label_ins_.append(i)
        label_ins.append(label_ins_)
    # print("test point")

    ####### instance-level mucov & mwcov #######
    sum_cov = 0
    sum_intersect = 0
    Edge_acc = 0
    # mean_cov_edge = 0
    # mean_weighted_cov_edge = 0
    num_gt_point = 0
    num_pr_point = 0
    for ip, ins_pr in enumerate(pred_ins):
        num_ins_pr_point = len(ins_pr)
        num_pr_point += num_ins_pr_point

    gt_k = 0

    for ig, ins_gt in enumerate(label_ins):
        ovmax = 0.
        intersect_max = []
        num_ins_gt_point = len(ins_gt)
        if num_ins_gt_point > 0:
            num_gt_point += num_ins_gt_point
            gt_k += 1
        for ip, ins_pr in enumerate(pred_ins):
            union = list(set(ins_gt).union(set(ins_pr)))
            intersect = list(set(ins_gt).intersection((set(ins_pr))))
            iou = float(len(intersect)) / len(union)

            if iou > ovmax:
                ovmax = iou
                ipmax = ip
                intersect_max = intersect

        if num_ins_gt_point > 0:
            # sum_cov += ovmax
            # mean_weighted_cov_edge += ovmax * num_ins_gt_point
            sum_intersect += len(intersect_max) if len(intersect_max) else 0.0

    
    if len(label_ins) != 0:
        # mean_cov_edge = sum_cov / gt_k    #len(label_ins)
        # mean_weighted_cov_edge = mean_weighted_cov_edge / num_gt_point
        Edge_acc = sum_intersect / num_gt_point

    
    return pred_ins_num, edge_valid, mean_cov, mean_weighted_cov, prec, rec, O_seg, U_seg, Edge_acc, copy #mean_cov_edge, mean_weighted_cov_edge
    # return pred_ins_num, mean_cov, mean_weighted_cov, prec, rec, O_seg, U_seg, None, None, copy
