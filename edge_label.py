import glob
import tqdm
import os
import numpy as np
from scipy.optimize import linear_sum_assignment
import itertools
from os.path import join,exists,dirname,abspath
import shutil
from scipy.spatial import cKDTree

# DATA_PATH = "building3d/scans/"
# data_file_all = sorted(glob.glob(os.path.join(DATA_PATH, '*_planes.txt')))

DATA_PATH = "ABCPart/scans_test/"
data_file_all = sorted(glob.glob(os.path.join(DATA_PATH, '*.txt')))


for file in data_file_all:
    # scan_name = os.path.basename(file).split('_')[0]
    # file_name = "building3d/scans/" + scan_name + ".txt"
    scan_name = os.path.basename(file).split('.')[0]
    file_name = DATA_PATH + scan_name + ".txt"
    print(scan_name)
    points = np.loadtxt(file_name)


    K = 15
    tree = cKDTree(points[:, :3])
    distances, indices = tree.query(points[:, :3], k=K+1)
    edge_label = np.ones((len(points), 1), dtype=np.float32)

    for i in range(len(points)):
        #distances, indices = tree.query(points[i], k=k + 1)
        #edge_label = np.ones((len(points), 1), dtype=np.float32)
        # print(points)
        p_l = points[indices[i, 0], 3]
        n_l = points[indices[i, 1:], 3]

        num = 0
        for j in range(K):
            if n_l[j] != p_l:
                num += 1

        if num > 0:
            edge_label[i, 0] = 0.0

    points_label = np.hstack((points[:, :4], edge_label))
    
    np.savetxt(file_name, points_label, fmt='%.6f')


for file in data_file_all:
    # scan_name = os.path.basename(file).split('_')[0]
    # file_name = "building3d/scans/" + scan_name + ".txt"
    scan_name = os.path.basename(file).split('.')[0]
    file_name = DATA_PATH + scan_name + ".txt"
    print(scan_name)
    points = np.loadtxt(file_name)
    indice = np.array([0, 1, 2, 3, -1])
    points_label = points[:, indice]

    np.savetxt(file_name, points_label, fmt='%.6f')
