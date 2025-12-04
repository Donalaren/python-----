import MDAnalysis as mda
from MDAnalysis.analysis.hydrogenbonds import HydrogenBondAnalysis
import networkx as nx
import numpy as np
from itertools import combinations
import multiprocessing
from multiprocessing import Pool
from collections import defaultdict

def compute_best_fit_plane(positions):
    """拟合最佳平面"""
    # 转换为numpy数组
    points = np.array(positions)
    centroid = np.mean(points, axis=0)
    # 构建协方差矩阵
    cov_matrix = np.cov((points - centroid).T)
    # 计算特征值和特征向量
    _, s, vh = np.linalg.svd(cov_matrix)
    # 平面法向量对应最小特征值的特征向量
    normal = vh[2]
    D = -np.dot(normal, centroid)
    return centroid, normal, D

def is_approximately_coplanar(positions, epsilon=0.5):
    """
    判断点集是否近似共面
    :param positions: 三维坐标点的列表，格式为[[x1,y1,z1], [x2,y2,z2], ...]
    :param epsilon: 允许的平面偏离阈值（默认0.1）
    :return: Boolean
    """
    centroid, normal, D = compute_best_fit_plane(positions)
    # 计算各点到平面的最大距离
    distances = np.abs(np.dot(positions - centroid, normal))
    max_distance = np.max(distances)
    return max_distance < epsilon

def classify_cup_lists(current, cup_lists):
    """将底环上下的共享氢键环分类"""
    _, normal, D = compute_best_fit_plane(current)
        # 分类cup_lists
    positive_rings = []
    negative_rings = []
    for ring, ring_positions in cup_lists:
        centroid = np.mean(ring_positions, axis=0)
        # 计算符号距离
        distance = np.dot(normal, centroid) + D
        if distance >= 0:
            positive_rings.append(ring)
        else:
            negative_rings.append(ring)       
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
    u = mda.Universe('prod.tpr','em.gro')# 给一个建模后的初始结构，先把原子按照坐标选中
    #water_O = u.select_atoms('prop x > 91.340 or prop x < 45.920 and name OW') # 几何选择会自动考虑周期性边界条件
    iceb_O = u.select_atoms('name OW and prop z < 40 and prop z > 10.62')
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
            if is_approximately_coplanar(ring_atoms.positions):
                rings_library.append(ring)
    for ring in rings_library:         
        if len(ring)==4:
            ring4s.append(ring)
        elif len(ring)==5:
            ring5s.append(ring)
        elif len(ring)==6:
            ring6s.append(ring)

###############################################################################################################
# find cups   
    # 建立氢键对索引
    hbond_dict = defaultdict(list)
    for idx, ring in enumerate(rings_library):
        for h in generate_hbonds(ring):
            hbond_dict[h].append(idx)    

    complete_cups = []
    incomplete_cups = []
    single_5rings = []
    single_6rings = []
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
            positive_rings, negative_rings = classify_cup_lists(current_atoms.positions, zip(cup_lists, cup_lists_positions))
            condition1 = all(len(hbond_dict[h]) > 1 for h in current_hbonds)
            if condition1:
                if len(positive_rings) == len(current) and len(negative_rings) == len(current):
                    if is_interconnected(positive_rings) and is_interconnected(negative_rings):
                        complete_cups.append([current] + positive_rings + negative_rings)
                    elif is_interconnected(positive_rings):
                        complete_cups.append([current] + positive_rings)
                        incomplete_cups.append([current] + negative_rings)
                    elif is_interconnected(negative_rings):
                        complete_cups.append([current] + negative_rings)
                        incomplete_cups.append([current] + positive_rings)  
                    else:
                        incomplete_cups.append([current] + positive_rings + negative_rings)      
                elif len(positive_rings) == len(current):
                    if is_interconnected(positive_rings):
                        complete_cups.append([current] + positive_rings)
                        incomplete_cups.append([current] + negative_rings)
                    else:
                        incomplete_cups.append([current] + positive_rings + negative_rings)
                elif len(negative_rings) == len(current):
                    if is_interconnected(negative_rings):
                        complete_cups.append([current] + negative_rings)  
                        incomplete_cups.append([current] + positive_rings)
                    else:
                        incomplete_cups.append([current] + positive_rings + negative_rings)
                else:
                    incomplete_cups.append([current] + positive_rings + negative_rings)
            else:
                incomplete_cups.append([current] + positive_rings + negative_rings)

        # condition1 = len(cup_lists) >= len(current)
        # condition2 = all(len(hbond_dict[h]) > 1 for h in generate_hbonds(current)) #current中的所有氢键对都被共用
        # condition3 = False
        # if condition1 and condition2 and cup_lists:
            # cup_hbond_sets = [generate_hbonds(sublist) for sublist in cup_lists]
            # condition3 = True
            # for i in range(len(cup_lists)):
                # overlap_count = 0
                # for j in range(len(cup_lists)):
                    # if i != j and (cup_hbond_sets[i] & cup_hbond_sets[j]):
                        # overlap_count += 1
                        # if overlap_count >= 2:
                            # break  # 提前终止内层循环
                # if overlap_count < 2:
                    # condition3 = False
                    # break  # 提前终止外层循环
        
        # if condition1 and condition2 and condition3:
            # complete_cup.append([current] + cup_lists)
        # elif cup_lists:
            # # 新增去重逻辑
            # entry = [current.copy()] + [lst.copy() for lst in cup_lists]
            # # 生成标准化标识：将每个子列表排序后转为元组，再整体排序
            # normalized = [tuple(sorted(sublist)) for sublist in entry]
            # normalized_key = tuple(sorted(normalized))
            # if normalized_key not in seen_entries:
                # incomplete_cup.append(entry)
                # seen_entries.add(normalized_key)  
        # elif len(current) == 5:
            # single_5ring.append(current)
        # elif len(current) == 6:
            # single_6ring.append(current)
    print(frame, len(complete_cups), len(incomplete_cups))
    return frame, u.trajectory.time, complete_cups, incomplete_cups, ring5s, ring6s
    
"""主函数结束"""
###############################################################################################################                    

if __name__ == '__main__': 
    u = mda.Universe('prod.tpr','prod.xtc')
    # cage_O.write("cage_0.gromacs",name="cage_O")
    # other_O.write("other_0.gromacs",name="other_O")
    frame_values = [_.frame for _ in u.trajectory[0:100:2]]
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
            f.write(f"时间: {frame_result[1]} fs\n")
            f.write(f"当前帧共 {len(frame_result[2])} 个complete_cup\n")
            f.write(f"当前帧共 {len(frame_result[3])} 个incomplete_cup\n")
            f.write(f"当前帧共 {len(frame_result[4])} 个五元环\n")
            f.write(f"当前帧共 {len(frame_result[5])} 个六元环\n")                        
            f.write("-" * 50 + "\n")
            # 写入详细信息
            f.write(f"complete_cups:\n")
            for idx, cup in enumerate(frame_result[2], 1):
                f.write(f"{idx}. {cup}\n")
            f.write(f"incomplete_cups:\n")
            for idx, cup in enumerate(frame_result[3], 1):
                f.write(f"{idx}. {cup}\n")            
                f.write("\n")
            f.write("=" * 50 + "\n\n")            
    
    with open('cluster_counts.txt', 'w', encoding='utf-8') as f:
        for frame_result in _rings_all_frames:
            f.write(f"{frame_result[0]} {frame_result[1]} {len(frame_result[2])} {len(frame_result[3])} {len(frame_result[4])} {len(frame_result[5])}\n")
         
    print('i love u')    