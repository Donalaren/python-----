import MDAnalysis as mda
import numpy as np
#import itertools
import matplotlib.pyplot as plt
import math # 以上均是引入的第三方数据库
import multiprocessing
from multiprocessing import Pool
from functools import partial
#from numba import jit

def cal_dihedral(ref_H, ref_O, neighbouring_O, neighbouring_H):
    ab = ref_O.position - ref_H.position
    bc = neighbouring_O.position - ref_O.position
    cd = neighbouring_H.position - neighbouring_O.position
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
    u = mda.Universe('prod.tpr','2.gro')# 给一个建模后的初始结构，先把原子按照坐标选中
    water_O = u.select_atoms('prop x > 91.340 or prop x < 45.920 and name OW') # 几何选择会自动考虑周期性边界条件
    ice_O = u.select_atoms('name OW and prop x < 91.340 and prop x > 45.920')
    indices1 = water_O.indices #将组内原子序号输出为array，以便于后面根据原子序号来创建原子组
    indices2 = ice_O.indices
    # print(len(all_O), len(water_O), len(ice_O))
    # print(ice_O.indices) # 将组内所有原子序号输出
    del u # 注意：删除或修改宇宙后，之前选中的原子组失效
    u = mda.Universe('prod.tpr','prod.xtc')
    water_O = u.atoms[indices1] #按照原子序号（index）选中原子；u.atoms[]既可以选中单个原子（方括号中只有一个数），又可以创建原子组。
    ice_O = u.atoms[indices2]
    u.trajectory[frame_index] # sets the Universe to point to that frame until the timestep next changes;之前选中的原子组中的原子位置也会更新(前提是选中原子的宇宙没被更改或删除)。
    waterb_O = water_O.select_atoms('around 6.53 global group iceb_O', iceb_O = iceb_O, updating = True) # 从原子组用选择语句创建新原子组时，选择语句中出现的原子组要前置global
    waternb_O = water_O.select_atoms('not global group waterb_O', waterb_O = waterb_O, updating = True) # 将研究对象分组
    #开始计算第一个分组
    F4s_1 = []
    for ref_O in water_O:
        ref_H1 = u.atoms[ref_O.index+1]
        ref_H2 = u.atoms[ref_O.index+2]
        ag_1 = mda.AtomGroup([ref_O]) # 新建只包含一个原子的组，为了适应下面的select-distance函数
        neighbouring_waters_1 = u.select_atoms('name OW and around 3.5 group ag_1', ag_1 = ag_1, updating = True) # AtomGroups can be created from a selection
        if len(neighbouring_waters_1) >= 1: 
            q = 0
            for i in range(0, len(neighbouring_waters_1)):
                neighbouring_O = neighbouring_waters_1[i] # three_waters_1是MDAnalysis中的AtomGroups,可以索引到单个原子，索引以0开始
                neighbouring_H1 = u.atoms[neighbouring_O.index+1]
                neighbouring_H2 = u.atoms[neighbouring_O.index+2]
                distance1 = np.linalg.norm(ref_H1.position-neighbouring_H1.position)
                distance2 = np.linalg.norm(ref_H1.position-neighbouring_H2.position)
                distance3 = np.linalg.norm(ref_H2.position-neighbouring_H1.position)
                distance4 = np.linalg.norm(ref_H2.position-neighbouring_H2.position)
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
                theta1 = cal_dihedral(ref_H, ref_O, neighbouring_O, neighbouring_H)
                q = q + math.cos(3 * theta1)
            F4_1 = q/len(neighbouring_waters_1)
            F4s_1.append(F4_1)
        else:
            continue
    sum_1 = 0
    for _F4 in F4s_1:
        sum_1 = sum_1 + _F4
    F4_avg_1 = sum_1/len(F4s_1)
    
    #开始计算第二个分组
    F4s_2 = []
    for ref_O in ice_O:
        ref_H1 = u.atoms[ref_O.index+1]
        ref_H2 = u.atoms[ref_O.index+2]
        ag_1 = mda.AtomGroup([ref_O]) # 新建只包含一个原子的组，为了适应下面的select-distance函数
        neighbouring_waters_1 = u.select_atoms('name OW and around 3.5 group ag_1', ag_1 = ag_1, updating = True) # AtomGroups can be created from a selection
        if len(neighbouring_waters_1) >= 1: 
            q = 0
            for i in range(0, len(neighbouring_waters_1)):
                neighbouring_O = neighbouring_waters_1[i] # three_waters_1是MDAnalysis中的AtomGroups,可以索引到单个原子，索引以0开始
                neighbouring_H1 = u.atoms[neighbouring_O.index+1]
                neighbouring_H2 = u.atoms[neighbouring_O.index+2]
                distance1 = np.linalg.norm(ref_H1.position-neighbouring_H1.position)
                distance2 = np.linalg.norm(ref_H1.position-neighbouring_H2.position)
                distance3 = np.linalg.norm(ref_H2.position-neighbouring_H1.position)
                distance4 = np.linalg.norm(ref_H2.position-neighbouring_H2.position)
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
                theta1 = cal_dihedral(ref_H, ref_O, neighbouring_O, neighbouring_H)
                q = q + math.cos(3 * theta1)
            F4_2 = q/len(neighbouring_waters_1)
            F4s_2.append(F4_2)
        else:
            continue
    sum_1 = 0
    for _F4 in F4s_2:
        sum_1 = sum_1 + _F4
    F4_avg_2 = sum_1/len(F4s_2)
    
    print(frame_index, u.trajectory.time, F4_avg_1, F4_avg_2)
    return frame_index, u.trajectory.time, F4_avg_1, F4_avg_2
    
if __name__ == '__main__': 
    u = mda.Universe('prod.tpr','prod.xtc')
    # cage_O.write("cage_0.gromacs",name="cage_O")
    # other_O.write("other_0.gromacs",name="other_O")
    frame_values = np.arange(u.trajectory.n_frames) # 将帧数形成array,作为后面并行函数的输入
    del u
    pool = Pool(72)
    F4_avg = pool.map_async(cal_F4_avg, frame_values)
    pool.close()
    pool.join()
    _F4_avg = F4_avg.get()
    with open('F4_all.txt', 'w') as file:
        for sublist in _F4_avg:
            for item in sublist:
                file.write(f'{item} ')
                #print(item, end=' ')
            file.write(f'\n')   
            #print( )
    print('i love meixue')
    
    #file.write(f'{u.trajectory.frame}, {u.trajectory.time}, {F4_avg_1}, {F4_avg_2} \n')
    
    

#F4s = []    
#for ref_O in other_O:
#    ag = mda.AtomGroup([ref_O]) # 新建只包含一个原子的组，为了适应下面的select-distance函数
#    three_waters = u.select_atoms('name OW and around 3.5 group ag', ag = ag, updating = True)
#    if len(three_waters) >= 2: 
#       F4 = cal_order(ref_O, three_waters)
#        F4s.append(F4)
#    else:
#        continue
#f = open('other_O.txt','w')
#for _F4 in F4s:
#    f.write(str(_F4))
#    f.write('\n')
#f.close()    
    