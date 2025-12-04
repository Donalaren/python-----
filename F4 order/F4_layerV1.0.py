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
    
def cal_dihedral(ref_H, ref_O, neighbouring_O, neighbouring_H, box):
    ab = pbc_distance_vector(ref_O.position, ref_H.position, box)[1]
    bc = pbc_distance_vector(neighbouring_O.position, ref_O.position, box)[1]
    cd = pbc_distance_vector(neighbouring_H.position, neighbouring_O.position, box)[1]   
    n1 = np.cross(ab, bc) #向量叉乘求法向量
    n2 = np.cross(bc, cd)
    magnitude_n1 = np.linalg.norm(n1)
    magnitude_n2 = np.linalg.norm(n2)
    dot_product = np.dot(n1, n2)
    costheta = dot_product / (magnitude_n1 * magnitude_n2)
    costheta_ = round(costheta, 5)
    theta = math.acos(costheta_) # 结果是弧度
    return theta
    
def cal_F4_avg(frame_index): # 计算单帧选定组中O原子的平均F4
    u = mda.Universe('prod.tpr','prod.gro')# 给一个建模后的初始结构，先把原子按照坐标选中
    #hydrate_O = u.select_atoms('prop z < 34.593 and name OW') # 几何选择会自动考虑周期性边界条件
    water_O = u.select_atoms('name OW')
    #indices1 = hydrate_O.indices #将组内原子序号输出为array，以便于后面根据原子序号来创建原子组
    indices2 = water_O.indices
    # print(len(all_O), len(water_O), len(ice_O))
    # print(ice_O.indices) # 将组内所有原子序号输出
    del u # 注意：删除或修改宇宙后，之前选中的原子组失效
    u = mda.Universe('prod.tpr','prod.xtc')
    #hydrate_O = u.atoms[indices1] #按照原子序号（index）选中原子；u.atoms[]既可以选中单个原子（方括号中只有一个数），又可以创建原子组。
    u.trajectory[frame_index] # sets the Universe to point to that frame until the timestep next changes;之前选中的原子组中的原子位置也会更新前提是选中原子的宇宙没被更改或删除)。
    water_O = u.atoms[indices2]
    #waterb_O = water_O.select_atoms('around 6.53 global group iceb_O', iceb_O = iceb_O, updating = True)  # 从原子组用选择语句创建新原子组时，选择语句中出现的原子组要前置global
    n_slices = 20 
    slice_width = u.dimensions[2] / n_slices
    z_centers = [(i + 0.5)*slice_width for i in range(n_slices)]
    OWgroups_z = [[] for _ in range(n_slices)]
    for OW in water_O:
        slice_idx = int(OW.position[2] // slice_width)
        if slice_idx > n_slices-1:
            slice_idx = slice_idx-n_slices+1
        OWgroups_z[slice_idx].append(OW)
    F4_avg_list = np.zeros(n_slices, dtype=float)
    for idx, OWgroup in enumerate(OWgroups_z):
        F4s_2 = []
        for ref_O in OWgroup:
            ref_H1 = u.atoms[ref_O.index+1]
            ref_H2 = u.atoms[ref_O.index+2]
            ag_1 = mda.AtomGroup([ref_O]) # 新建只包含一个原子的组，为了适应下面的select-distance函数
            neighbouring_waters_1 = u.select_atoms('name OW and around 3.5 group ag_1', ag_1 = ag_1, updating = True) # AtomGroups can be created from a selection
            if len(neighbouring_waters_1) >= 2: 
                q = 0
                for i in range(0, len(neighbouring_waters_1)):
                    neighbouring_O = neighbouring_waters_1[i] # three_waters_1是MDAnalysis中的AtomGroups,可以索引到单个原子，索引以0开始
                    neighbouring_H1 = u.atoms[neighbouring_O.index+1]
                    neighbouring_H2 = u.atoms[neighbouring_O.index+2]
                    distance1 = pbc_distance_vector(ref_H1.position, neighbouring_H1.position, u.dimensions)[0]
                    distance2 = pbc_distance_vector(ref_H1.position, neighbouring_H2.position, u.dimensions)[0]
                    distance3 = pbc_distance_vector(ref_H2.position, neighbouring_H1.position, u.dimensions)[0]
                    distance4 = pbc_distance_vector(ref_H2.position, neighbouring_H2.position, u.dimensions)[0]
                    _max = max (distance1, distance2, distance3, distance4) 
                    if _max == distance1:
                        ref_H = ref_H1
                        neighbouring_H = neighbouring_H1
                    elif _max == distance2:
                        ref_H = ref_H1
                        neighbouring_H = neighbouring_H2
                    elif _max == distance3:
                        ref_H = ref_H2
                        neighbouring_H = neighbouring_H1
                    else:
                        ref_H = ref_H2
                        neighbouring_H = neighbouring_H2
                    theta1 = cal_dihedral(ref_H, ref_O, neighbouring_O, neighbouring_H, u.dimensions)
                    q = q + math.cos(3 * theta1)
                F4_2 = q/len(neighbouring_waters_1)
                F4s_2.append(F4_2)
            else:
                continue
        if len(F4s_2) > 0:
            F4_avg_2 = sum(F4s_2)/len(F4s_2)
            F4_avg_list[idx] = F4_avg_2
        else:
            F4_avg_list[idx] = -1
        print(frame_index, idx, F4_avg_list[idx])
    return frame_index, u.trajectory.time, z_centers, F4_avg_list
    
if __name__ == '__main__': 
    u = mda.Universe('prod.tpr','prod.xtc')
    # cage_O.write("cage_0.gromacs",name="cage_O")
    # other_O.write("other_0.gromacs",name="other_O")
    frame_values = [_.frame for _ in u.trajectory[0:50001:10]] 
    del u
    pool = Pool(72)
    F4_avg = pool.map_async(cal_F4_avg, frame_values)
    pool.close()
    pool.join()
    _F4_avg = F4_avg.get()
    with open('F4_cloud_data.txt', 'w') as f:
        # 写入列标题
        f.write("Frame\tTime\tPosition\tValue\n")
        for frame_result in _F4_avg:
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
