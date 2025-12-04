import MDAnalysis as mda
import numpy as np
#import itertools
import matplotlib.pyplot as plt
import math # 以上均是引入的第三方数据库
import multiprocessing
from multiprocessing import Pool
from functools import partial
from MDAnalysis.lib.distances import minimize_vectors

def pbc_distance_vector(atom1, atom2, box):
    vector = atom1 - atom2
    # 应用 PBC 最小化位移
    min_vector = minimize_vectors(vector, box)
    distance = np.linalg.norm(min_vector)
    # vector = vectors[0] #向量 (从atom2指向atom1)
    return distance, min_vector

def cal_cosAOB(A, O, B, box):
    AO = pbc_distance_vector(A, O, box)[1]
    BO = pbc_distance_vector(B, O, box)[1]
    dot_product = np.dot(AO, BO) #向量内积
    magnitude_AO = np.linalg.norm(AO) #向量的模、两点之间的距离
    magnitude_BO = np.linalg.norm(BO)
    cosAOB = dot_product / (magnitude_AO * magnitude_BO) #向量夹角
    return cosAOB

def cal_order(ref_water, three_waters, box): # 计算单个O原子的AOP
    q = 0
    for i in range(0, len(three_waters)):
        for j in range(i+1, len(three_waters)):
            waterA = three_waters[i] # three_waters_1是MDAnalysis中的AtomGroups,可以索引到单个原子，索引以0开始
            waterB = three_waters[j]
            cosAOB =cal_cosAOB(waterA.position, ref_water.position, waterB.position, box)
            q = q+(cosAOB*abs(cosAOB)+1/9) ** 2
    AOP = (2*q)/(len(three_waters)*(len(three_waters)-1))
    return AOP    

def cal_AOP_avg(frame_index): # 计算单帧选定组中O原子的平均AOP
    u = mda.Universe('prod.tpr','prod.gro')# 给一个建模后的初始结构，先把原子按照坐标选中
    water_O = u.select_atoms('name OW')
    indices2 = water_O.indices
    del u # 注意：删除或修改宇宙后，之前选中的原子组失效
    u = mda.Universe('prod.tpr','prod.xtc')
    u.trajectory[frame_index] # sets the Universe to point to that frame until the timestep next changes;之前选中的原子组中的原子位置也会更新前提是选中原子的宇宙没被更改或删除)。
    water_O = u.atoms[indices2]
    n_slices = 20 
    slice_width = u.dimensions[2] / n_slices
    z_centers = [(i + 0.5)*slice_width for i in range(n_slices)]
    OWgroups_z = [[] for _ in range(n_slices)]    
    for OW in water_O:
        slice_idx = int(OW.position[2] // slice_width)
        if slice_idx > n_slices-1:
            slice_idx = slice_idx-n_slices+1
        OWgroups_z[slice_idx].append(OW)
    AOP_avg_list = np.zeros(n_slices, dtype=float)
    for idx, OWgroup in enumerate(OWgroups_z):
        AOPs_1 = []
        for ref_O in OWgroup:
            ag_1 = mda.AtomGroup([ref_O]) # 新建只包含一个原子的组，为了适应下面的select-distance函数
            three_waters_1 = u.select_atoms('name OW and around 3.5 group ag_1', ag_1 = ag_1, updating = True) # AtomGroups can be created from a selection
            if len(three_waters_1) >= 2: 
               AOP_1 = cal_order(ref_O, three_waters_1, u.dimensions)
               AOPs_1.append(AOP_1)
            else:
                continue
        if len(AOPs_1) > 0:
            AOP_avg_1 = sum(AOPs_1)/len(AOPs_1)
            AOP_avg_list[idx] = AOP_avg_1
        else:
            AOP_avg_list[idx] = -1
        print(frame_index, idx, AOP_avg_list[idx])
    return frame_index, u.trajectory.time, z_centers, AOP_avg_list
    
if __name__ == '__main__': 
    u = mda.Universe('prod.tpr','prod.xtc')
    # cage_O.write("cage_0.gromacs",name="cage_O")
    # other_O.write("other_0.gromacs",name="other_O")
    frame_values = [_.frame for _ in u.trajectory[0:5001:100]] 
    del u
    pool = Pool(72)
    AOP_avg = pool.map_async(cal_AOP_avg, frame_values)
    pool.close()
    pool.join()
    _AOP_avg = AOP_avg.get()
    with open('AOP_cloud_data1.txt', 'w') as f:
        # 写入列标题
        f.write("Frame\tTime\tPosition\tValue\n")
        for frame_result in _AOP_avg:
            frame_num = frame_result[0]
            time_val = frame_result[1]
            positions = frame_result[2]
            values = frame_result[3]
            # 检查坐标和值列表长度是否一致
            if len(positions) != len(values):
                raise ValueError(f"帧 {frame_num} 的坐标列表({len(positions)})和值列表({len(values)})长度不一致")
            # 为每个坐标值对写入一行
            for i, value in enumerate(values):
                if not np.isnan(value): 
                # 写入行数据（制表符分隔）
                    f.write(f"{frame_num}\t{time_val}\t{positions[i]}\t{value}\n") 
    print('i love u')
    