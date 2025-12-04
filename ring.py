import MDAnalysis as mda
from MDAnalysis.analysis.hydrogenbonds import HydrogenBondAnalysis
import networkx as nx
import numpy as np
from itertools import combinations
import multiprocessing
from multiprocessing import Pool
from collections import defaultdict

def compute_best_fit_plane(positions):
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
    print(frame, len(ring5s))        
    return frame, u.trajectory.time, ring5s, ring6s

    
###############################################################################################################
if __name__ == '__main__': 
    u = mda.Universe('prod.tpr','prod.xtc')
    # cage_O.write("cage_0.gromacs",name="cage_O")
    # other_O.write("other_0.gromacs",name="other_O")
    frame_values = [_.frame for _ in u.trajectory[0:1000:2]]
    del u
    pool = Pool(72)
    rings_all_frames = pool.map_async(detect_rings, frame_values)
    pool.close()
    pool.join()
    _rings_all_frames = rings_all_frames.get()

###############################################################################################################
#处理由六元环转换而来的五元环
    processed_data = []
    for frame in _rings_all_frames:
        frame_number = frame[0]
        time = frame[1]
        five_rings = frame[2]
        # 存储（集合形式，原始列表）的元组
        six_rings = [(set(six), six) for six in frame[3]]
        processed_data.append((frame_number, time, five_rings, six_rings))
    
    results = []
   
    for current_idx in range(len(processed_data)):
        current_frame = processed_data[current_idx]
        current_frame_number = current_frame[0]
        current_five_rings = current_frame[2]
        
        # 获取最近10帧（包括当前帧）
        start_idx = max(0, current_idx - 5)  # 保证最少取到当前帧
        recent_frames = processed_data[start_idx:current_idx]
        
        frame_results = []
        
        for five_ring in current_five_rings:
            five_set = set(five_ring)
            matches = []
            
            # 检查最近10帧中的每个6元环
            for frame in recent_frames:
                frame_num = frame[0]
                for six_set, six_ring in frame[3]:
                    if five_set.issubset(six_set):
                        matches.append((frame_num, six_ring))
            
            # 如果找到匹配项则记录结果
            if matches:
                frame_results.append({
                    'five_ring': five_ring,
                    'matches': matches
                })
        
        # 将当前帧结果添加到总结果
        results.append({
            'frame_number': current_frame_number,
            'time': current_frame[1],
            'matched_5rings': frame_results,
            '5rings': len(current_five_rings)            
        })
        print(f'{current_idx} -_-')
###############################################################################################################
    # 打印结果示例
    with open('ring_details.txt', 'w', encoding='utf-8') as f:
        for frame_result in results:
            # 写入帧头信息
            f.write(f"帧号: {frame_result['frame_number']}\n")
            f.write(f"时间: {frame_result['time']} fs\n")
            f.write(f"找到 {len(frame_result['matched_5rings'])} 个被包含的5元环\n")
            f.write(f"当前帧共 {frame_result['5rings']} 个5元环\n")
            f.write("-" * 50 + "\n")
            
            # 写入每个5元环的匹配信息
            for idx, matched in enumerate(frame_result['matched_5rings'], 1):
                f.write(f"{idx}. 被包含的5元环: {matched['five_ring']}\n")
                for match in matched['matches']:
                    f.write(f"   ▷ 包含于帧 {match[0]} 的6元环: {match[1]}\n")
                f.write("\n")
            f.write("=" * 50 + "\n\n")
            
    with open('ring_counts.txt', 'w', encoding='utf-8') as f:
        for frame_result in results:
            f.write(f"{frame_result['frame_number']} {frame_result['time']} {len(frame_result['matched_5rings'])} {frame_result['5rings']}\n")
         
    print('i love u')

    # with open('cluster.txt', 'w') as file:
        # for sublist in _rings_all_frames:
            # for item in sublist:
                # file.write(f'{item} ')
                # #print(item, end=' ')
            # file.write(f'\n')   
            # #print( )
    # print('i love u')