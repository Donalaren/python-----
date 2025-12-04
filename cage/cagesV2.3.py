import MDAnalysis as mda
from MDAnalysis.analysis.hydrogenbonds import HydrogenBondAnalysis
from MDAnalysis.lib.distances import minimize_vectors
import networkx as nx
import numpy as np
from itertools import combinations
import multiprocessing
from multiprocessing import Pool
from collections import defaultdict
from scipy.spatial import ConvexHull

def pbc_adjusted_pos(atomgroups_positions1, atomgroups_positions2, box):
    if len(atomgroups_positions1) == 0:
        return np.array([0, 0, 0])
    # 获取盒子信息（支持正交/三斜盒子）
    if box is None:
        return atomgroups_positions1.mean(axis=0)
    if len(box) != 6:
        raise ValueError(f"盒子维度必须是长度为6的数组，实际长度: {len(box)}")
    if not isinstance(box, (list, tuple, np.ndarray)):
        raise TypeError("盒子信息必须是数组类型")
    if len(atomgroups_positions1) != 0 and atomgroups_positions2 is not None:
        # 选择参考点（第一个原子）
        ref = atomgroups_positions1[0]
        # 计算组1到参考点的位移向量
        vectors1 = atomgroups_positions1 - ref
        # 应用 PBC 最小化位移
        min_vectors1 = minimize_vectors(vectors1, box)
        # 调整坐标到参考点附近
        adjusted_pos1 = ref + min_vectors1
        # 计算组2到参考点的位移向量
        vectors2 = atomgroups_positions2 - ref
        # 应用 PBC 最小化位移
        min_vectors2 = minimize_vectors(vectors2, box)
        # 调整坐标到参考点附近
        adjusted_pos2 = ref + min_vectors2
        return adjusted_pos1, adjusted_pos2
    if len(atomgroups_positions1) != 0 and atomgroups_positions2 is None:
        ref = atomgroups_positions1[0]
        # 计算组1到参考点的位移向量
        vectors1 = atomgroups_positions1 - ref
        # 应用 PBC 最小化位移
        min_vectors1 = minimize_vectors(vectors1, box)
        # 调整坐标到参考点附近
        adjusted_pos1 = ref + min_vectors1
        return adjusted_pos1


def compute_best_fit_plane(positions, box):
    """拟合最佳平面"""
    # 转换为numpy数组
    pbc_positions = pbc_adjusted_pos(positions, None, box)
    points = np.array(pbc_positions)
    centroid = np.mean(points, axis=0)
    # 构建协方差矩阵
    cov_matrix = np.cov((points - centroid).T)
    # 计算特征值和特征向量
    _, s, vh = np.linalg.svd(cov_matrix)
    # 平面法向量对应最小特征值的特征向量
    normal = vh[2]
    D = -np.dot(normal, centroid)
    return centroid, normal, D

def is_approximately_coplanar(positions, box):
    """
    判断点集是否近似共面
    :param positions: 三维坐标点的列表，格式为[[x1,y1,z1], [x2,y2,z2], ...]
    :param epsilon: 允许的平面偏离阈值（默认0.1）
    :return: Boolean
    """
    epsilon=0.5
    pbc_positions = pbc_adjusted_pos(positions, None, box)
    centroid, normal, D = compute_best_fit_plane(pbc_positions, box)
    # 计算各点到平面的最大距离
    distances = np.abs(np.dot(pbc_positions - centroid, normal))
    max_distance = np.max(distances)
    return max_distance < epsilon

def classify_cup_lists(current, cup_lists, box):
    """将底环上下的共享氢键环分类"""
    cup_rings, cup_rings_position = zip(*cup_lists)
    # 记录原始结构cup_lists
    original_shape = [len(sublist) for sublist in cup_rings_position]
    total_atoms = sum(original_shape)
    # 展平环结构：(10环,5原子,3坐标) -> (50原子,3坐标)
    flat_coords = np.concatenate(cup_rings_position)
    pbc_flat_coords, pbc_current_positions = pbc_adjusted_pos(flat_coords, current, box)
    # 按原始结构还原cup_lists
    pbc_cup_ring_positions = []
    idx = 0
    for ring_size in original_shape:
        pbc_cup_ring_positions.append(pbc_flat_coords[idx:idx+ring_size])
        idx += ring_size
    _, normal, D = compute_best_fit_plane(pbc_current_positions, box)
    # 分类cup_lists
    positive_rings = []
    negative_rings = []
    for id_cup, pbc_ring_positions in enumerate(pbc_cup_ring_positions):
        centroid = np.mean(pbc_ring_positions, axis=0)
        # 计算符号距离
        distance = np.dot(normal, centroid) + D
        if distance >= 0:
            positive_rings.append(cup_rings[id_cup])
        else:
            negative_rings.append(cup_rings[id_cup])       
    return positive_rings, negative_rings
    
def generate_hbonds(ring):
    """生成排序后的氢键对"""
    hbonds = set()
    n = len(ring)
    for i in range(n):
        a, b = ring[i], ring[(i+1)%n]
        hbonds.add(tuple(sorted((a, b))))
    return hbonds
    
def is_interconnected(positive_rings):
    """判断多个环是否内部互联：每个换与2个其他环共享氢键对"""
    cup_hbond_sets = [generate_hbonds(sublist) for sublist in positive_rings]
    condition3 = True
    for i in range(len(positive_rings)):
        overlap_count = 0
        for j in range(len(positive_rings)):
            if i != j and (cup_hbond_sets[i] & cup_hbond_sets[j]):
                overlap_count += 1
                if overlap_count >= 2:
                    break  # 提前终止内层循环
        if overlap_count < 2:
           condition3 = False
           break  # 提前终止外层循环
    return condition3
    
###############################################################################################################                    
"""主函数开始"""
def detect_rings(frame): 
    u = mda.Universe('prod.tpr','2.gro')# 给一个建模后的初始结构，先把原子按照坐标选中
    #water_O = u.select_atoms('prop x > 91.340 or prop x < 45.920 and name OW') # 几何选择会自动考虑周期性边界条件
    iceb_O = u.select_atoms('name OW and resname SOL')
    #iceb_O = u.select_atoms('name OW and prop z > 33')
    #indices1 = water_O.indices #将组内原子序号输出为array，以便于后面根据原子序号来创建原子组
    indices2 = iceb_O.indices
    del u # 注意：删除或修改宇宙后，之前选中的原子组失效
    u = mda.Universe('prod.tpr','prod.xtc')
    u.trajectory[frame]
    #water_O = u.atoms[indices1] #按照原子序号（index）选中原子；u.atoms[]既可以选中单个原子（方括号中只有一个数），又可以创建原子组。
    iceb_O = u.atoms[indices2] 
    newseg = u.add_Segment(segid='seg_iceb_O') # Adding a Segment to a Universe
    iceb_O.residues.segments = newseg # reset the Segment for iceboundary
 
###############################################################################################################
# 氢键分析参数设置

    hbonds = HydrogenBondAnalysis(
    universe=u,
    donors_sel=None,
    hydrogens_sel="name HW1 HW2 and segid seg_iceb_O", # 氢键分析的选择语句不能选组，但可以选残疾或片段。事实上，可以用f'{}'转义来引入变量。可以将update_selections=False，在第一帧通过几何位置来选取。
    acceptors_sel="name OW and segid seg_iceb_O",
    d_a_cutoff=3.5,
    d_h_a_angle_cutoff=140,
    update_selections=False
)
    
    hbonds.run(
    start=frame,
    stop=frame+1,
    step=None,
    verbose=True
)
    u.trajectory[frame]
    
###############################################################################################################
# 分析当前帧的氢键环
    d_a_pairs = []
    for result in hbonds.results.hbonds: # [frame, donor_index, hydrogen_index, acceptor_index, DA_distance, DHA_angle]
        d_a_pairs.append([int(result[1]),int(result[3])])
    # 构建氢键网络图
    G = nx.Graph()
    for d_a in d_a_pairs:
        G.add_edge(d_a[0], d_a[1])
    ring4s = []
    ring5s = []
    ring6s = []
    rings_library = []
    # 查找所有环结构
    _rings_library = nx.simple_cycles(G, length_bound=6)
    for ring in _rings_library:
        if len(ring) >= 4:
            ring_atoms = u.atoms[ring]
            if is_approximately_coplanar(ring_atoms.positions, u.dimensions):
                rings_library.append(ring)
    for ring in rings_library:         
        if len(ring)==4:
            ring4s.append(ring)
        elif len(ring)==5:
            ring5s.append(ring)
        elif len(ring)==6:
            ring6s.append(ring)
    n_slices = 20 
    # 获取当前帧盒子信息 
    slice_width = u.dimensions[2] / n_slices
    # 初始化本帧计数器
    slice_counts = np.zeros(n_slices, dtype=int)
    z_centers = [(i + 0.5)*slice_width for i in range(n_slices)]
    # 遍历所有五元环
    for ring in ring5s:
        # 获取原子坐标
        pbc_ring_positions = pbc_adjusted_pos(u.atoms[ring].positions, None, u.dimensions)
        # 计算质心坐标（考虑PBC）
        centroid = pbc_ring_positions.mean(axis=0)
        # 确定切片索引
        slice_idx = int(centroid[2] // slice_width)
        if slice_idx > n_slices-1:
            slice_idx = slice_idx-n_slices+1
        slice_counts[slice_idx] += 1
        
###############################################################################################################
# find cups   
    # 建立氢键对索引
    hbond_dict = defaultdict(list)
    for idx, ring in enumerate(rings_library):
        for h in generate_hbonds(ring):
            hbond_dict[h].append(idx)  

    complete_cups = []
    _incomplete_cups = []
    incomplete_cups = []
    seen = set()
    for idx, current in enumerate(rings_library):
        related = set()
        # 收集所有相关索引
        for h in generate_hbonds(current):
            related.update(hbond_dict[h])
        related.discard(idx)  # 排除自身
        cup_lists = [rings_library[i] for i in related]
        if cup_lists:
            current_hbonds = generate_hbonds(current)
            current_atoms = u.atoms[current]
            cup_lists_positions = [u.atoms[ring].positions for ring in cup_lists]
            positive_rings, negative_rings = classify_cup_lists(current_atoms.positions, zip(cup_lists, cup_lists_positions), u.dimensions)
            condition1 = all(len(hbond_dict[h]) > 1 for h in current_hbonds)
            if condition1:
                if len(positive_rings) == len(current) and len(negative_rings) == len(current):
                    if is_interconnected(positive_rings) and is_interconnected(negative_rings):
                        complete_cups.append([current] + positive_rings )
                        complete_cups.append([current] + negative_rings)
                    elif is_interconnected(positive_rings):
                        complete_cups.append([current] + positive_rings)
                        _incomplete_cups.append([current] + negative_rings)
                    elif is_interconnected(negative_rings):
                        complete_cups.append([current] + negative_rings)
                        _incomplete_cups.append([current] + positive_rings)  
                    else:
                        _incomplete_cups.append([current] + positive_rings + negative_rings)      
                elif len(positive_rings) == len(current):
                    if is_interconnected(positive_rings):
                        complete_cups.append([current] + positive_rings)
                        _incomplete_cups.append([current] + negative_rings)
                    else:
                        _incomplete_cups.append([current] + positive_rings + negative_rings)
                elif len(negative_rings) == len(current):
                    if is_interconnected(negative_rings):
                        complete_cups.append([current] + negative_rings)  
                        _incomplete_cups.append([current] + positive_rings)
                    else:
                        _incomplete_cups.append([current] + positive_rings + negative_rings)
                else:
                    _incomplete_cups.append([current] + positive_rings + negative_rings)
            else:
                _incomplete_cups.append([current] + positive_rings + negative_rings)
    for cup in _incomplete_cups:
        signature = tuple(sorted(tuple(sorted(ring)) for ring in cup))
        if signature not in seen:
            seen.add(signature)
            incomplete_cups.append(cup)        

#根据complete cups寻找complete cages    
    _cages_5_12 = []  # 存储5_12笼
    _cages_5_12_6_2 = []  # 存储5_12_6_2笼
    for i in range(len(complete_cups)):
        cup_i = complete_cups[i]
        # 检查cup_i是否所有环都是5元环
        if all(len(ring) == 5 for ring in cup_i):
            for j in range(len(complete_cups)):
                if i == j:
                    continue
                cup_j = complete_cups[j]
                # 检查cup_j是否所有环都是5元环
                if not all(len(ring) == 5 for ring in cup_j):
                    continue
                # 计算cup_i和cup_j之间的总共享氢键数
                total_shared = 0
                # 检查cup_i的每个环与cup_j的每个环的共享氢键
                for ring_i in cup_i:
                    ring_shared = 0
                    for ring_j in cup_j:
                        ring_shared += len(generate_hbonds(ring_i) & generate_hbonds(ring_j))
                    # 每个环必须恰好共享2个氢键或0个氢键
                    if (ring_shared == 2 or ring_shared == 0):
                        total_shared += ring_shared
                    else:
                        break
                if total_shared == 10:# 总共享氢键数必须是10
                    # 合并两个cup的环
                    new_cage = cup_i + cup_j
                    _cages_5_12.append(new_cage)

    # 条件2：处理第一个环是6元环的cup
    for i in range(len(complete_cups)):
        cup_i = complete_cups[i]
        # 检查第一个环是否是6元环
        if len(cup_i[0]) == 6:
            for j in range(len(complete_cups)):
                if i == j:
                    continue
                cup_j = complete_cups[j]
                if not len(cup_j[0]) == 6:
                    continue
                # 计算cup_i和cup_j之间的总共享氢键数
                total_shared = 0
                # 检查cup_i的前6个环（每个环必须共享2个氢键）
                for ring_i in cup_i:
                    ring_shared = 0
                    for ring_j in cup_j:
                        ring_shared += len(generate_hbonds(ring_i) & generate_hbonds(ring_j))
                    # 每个环必须恰好共享2个氢键或0个氢键
                    if (ring_shared == 2 or ring_shared == 0):
                        total_shared += ring_shared
                    else:
                        break
                if total_shared == 12:# 总共享氢键数必须是10
                    # 合并两个cup的环
                    new_cage = cup_i + cup_j
                    _cages_5_12_6_2.append(new_cage) 
    cages_5_12 = []  # 存储5_12笼
    cages_5_12_6_2 = []  # 存储5_12_6_2笼
    seen = set()                
    for cage in _cages_5_12:
        signature = tuple(sorted(tuple(sorted(ring)) for ring in cage))
        if signature not in seen:
            seen.add(signature)
            cages_5_12.append(cage)  
    for cage in _cages_5_12_6_2:
        signature = tuple(sorted(tuple(sorted(ring)) for ring in cage))
        if signature not in seen:
            seen.add(signature)
            cages_5_12_6_2.append(cage)              
    
    ## 寻找笼中客体分子 ##
    internal_atoms_5_12 = []
    internal_atoms_5_12_6_2 = []
    for cage in cages_5_12:
        surface_atoms = set()
        for ring in cage:
            surface_atoms.update(ring)  
        surface_coords = pbc_adjusted_pos(u.atoms[list(surface_atoms)].positions, None, u.dimensions)
        surface_centroid = np.mean(surface_coords, axis=0)
        internal_C = u.select_atoms(f"name CH401 and point {surface_centroid[0]} {surface_centroid[1]} {surface_centroid[2]} 3.5")
        internal_atoms_5_12.append(internal_C.indices)                
    
    for cage in cages_5_12_6_2:
        surface_atoms = set()
        for ring in cage:
            surface_atoms.update(ring)  
        surface_coords = pbc_adjusted_pos(u.atoms[list(surface_atoms)].positions, None, u.dimensions)
        surface_centroid = np.mean(surface_coords, axis=0)
        internal_C = u.select_atoms(f"name CH401 and point {surface_centroid[0]} {surface_centroid[1]} {surface_centroid[2]} 3.5")
        internal_atoms_5_12_6_2.append(internal_C.indices)  
    
    print(frame, len(cages_5_12), len(cages_5_12_6_2))
    return frame, u.trajectory.time, cages_5_12, cages_5_12_6_2, ring5s, ring6s, z_centers, slice_counts, internal_atoms_5_12, internal_atoms_5_12_6_2
    
"""主函数结束"""
###############################################################################################################                    

if __name__ == '__main__': 
    u = mda.Universe('prod.tpr','prod.xtc')
    # cage_O.write("cage_0.gromacs",name="cage_O")
    # other_O.write("other_0.gromacs",name="other_O")
    frame_values = [_.frame for _ in u.trajectory[0:50001:100]]
    del u
    pool = Pool(72)
    rings_all_frames = pool.map_async(detect_rings, frame_values)
    pool.close()
    pool.join()
    _rings_all_frames = rings_all_frames.get()
    with open('cluster_detials.txt', 'w') as f:
        for frame_result in _rings_all_frames:
            # 写入帧头信息
            f.write(f"帧号: {frame_result[0]}\n")
            f.write(f"时间: {frame_result[1]} ps\n")
            f.write(f"当前帧共 {len(frame_result[2])} 个cages_5_12\n")
            f.write(f"当前帧共 {len(frame_result[3])} 个cages_5_12_6_2\n")
            f.write(f"当前帧共 {len(frame_result[4])} 个五元环\n")
            f.write(f"当前帧共 {len(frame_result[5])} 个六元环\n")
            f.write(f"当前帧共 {len(frame_result[8])} 个guest_5_12\n")
            f.write(f"当前帧共 {len(frame_result[9])} 个guest_5_12_6_2\n")
            f.write("-" * 50 + "\n")
            # 写入详细信息
            f.write(f"cages_5_12:\n")
            for idx, cup in enumerate(frame_result[2], 1):
                f.write(f"{idx}. {cup}\n")
            f.write(f"cages_5_12_6_2:\n")
            for idx, cup in enumerate(frame_result[3], 1):
                f.write(f"{idx}. {cup}\n")            
                f.write("\n")
            f.write(f"guest_5_12:\n")              
            f.write(' '.join(map(str, [item for sublist in frame_result[8] for item in sublist])))
            f.write("\n")
            f.write(f"guest_5_12_6_2:\n")
            f.write(' '.join(map(str, [item for sublist in frame_result[9] for item in sublist])))
            f.write("\n")                
            f.write("=" * 50 + "\n\n")            
    
    with open('cluster_counts.txt', 'w', encoding='utf-8') as f:
        for frame_result in _rings_all_frames:
            f.write(f"{frame_result[0]}\t{frame_result[1]}\t{len(frame_result[2])}\t{len(frame_result[3])}\t{len(frame_result[4])}\t{len(frame_result[5])}\n")
    
    # with open('5rings_cloud_data.txt', 'w') as f:
        # # 写入列标题
        # f.write("Frame\tTime\tPosition\tValue\n")
        # for frame_result in _rings_all_frames:
            # frame_num = frame_result[0]
            # time_val = frame_result[1]
            # positions = frame_result[6]
            # values = frame_result[7]
            # # 检查坐标和值列表长度是否一致
            # if len(positions) != len(values):
                # raise ValueError(f"帧 {frame_num} 的坐标列表({len(positions)})和值列表({len(values)})长度不一致")
            # # 为每个坐标值对写入一行
            # for i, pos in enumerate(positions):
                # # 处理坐标格式（支持元组、列表或单个值）
                # if isinstance(pos, (list, tuple)):
                    # pos_str = "(" + ",".join(map(str, pos)) + ")"
                # else:
                    # pos_str = str(pos)
                # # 写入行数据（制表符分隔）
                # f.write(f"{frame_num}\t{time_val}\t{pos_str}\t{values[i]}\n")
     
    print('i love u')    