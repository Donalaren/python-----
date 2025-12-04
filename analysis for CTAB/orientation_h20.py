import numpy as np
import MDAnalysis as mda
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
    
def cal_orientation(frame_index): # 计算单帧选定组中O原子的平均F4
    u = mda.Universe('prod.tpr','prod.gro')# 给一个建模后的初始结构，先把原子按照坐标选中
    water_O = u.select_atoms('name OW') #几何选择会自动考虑周期性边界条件
    indices2 = water_O.indices
    del u # 注意：删除或修改宇宙后，之前选中的原子组失效
    u = mda.Universe('prod.tpr','prod.xtc')
    #hydrate_O = u.atoms[indices1] #按照原子序号（index）选中原子；u.atoms[]既可以选中单个原子（方括号中只有一个数），又可以创建原子组。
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
    orientation_list = np.zeros(n_slices, dtype=float)
    for idx, OWgroup in enumerate(OWgroups_z):
        angles = []
        for O in OWgroup:
            H1 = u.atoms[O.index+1]
            H2 = u.atoms[O.index+2]
            # 计算OH向量
            oh1 = pbc_distance_vector(H1.position, O.position, u.dimensions)[1]
            oh2 = pbc_distance_vector(H2.position, O.position, u.dimensions)[1]
            # 计算角平分线向量
            bisector = oh1 + oh2
            bisector /= np.linalg.norm(bisector)
            # 计算与z轴的夹角
            z_axis = np.array([0, 0, 1])
            angle = np.degrees(np.arccos(np.dot(bisector, z_axis)))
            angles.append(angle)
        if len(angles) > 0:
            avg_angle = np.mean(angles)
            orientation_list[idx] = avg_angle
        else:
            orientation_list[idx] = None
        print(frame_index, idx, orientation_list[idx])
    return frame_index, u.trajectory.time, z_centers, orientation_list

if __name__ == '__main__': 
    u = mda.Universe('prod.tpr','prod.xtc')
    # cage_O.write("cage_0.gromacs",name="cage_O")
    # other_O.write("other_0.gromacs",name="other_O")
    frame_values = [_.frame for _ in u.trajectory[0:50001:10]] 
    del u
    pool = Pool(72)
    orientation = pool.map_async(cal_orientation, frame_values)
    pool.close()
    pool.join()
    _orientation = orientation.get()
    with open('orientation_cloud_data.txt', 'w') as f:
        # 写入列标题
        f.write("Frame\tTime\tPosition\tValue\n")
        for frame_result in _orientation:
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
