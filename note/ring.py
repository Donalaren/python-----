import MDAnalysis as mda
from MDAnalysis.analysis.hydrogenbonds import HydrogenBondAnalysis
import networkx as nx
import numpy as np
from itertools import combinations
import multiprocessing
from multiprocessing import Pool

def detect_rings(frame): 
    u = mda.Universe('prod.tpr','2.gro')# 给一个建模后的初始结构，先把原子按照坐标选中
    #water_O = u.select_atoms('prop x > 91.340 or prop x < 45.920 and name OW') # 几何选择会自动考虑周期性边界条件
    iceb_O = u.select_atoms('name OW and prop z < 29.299 and prop z > 18.499')
    #indices1 = water_O.indices #将组内原子序号输出为array，以便于后面根据原子序号来创建原子组
    indices2 = iceb_O.indices
    del u # 注意：删除或修改宇宙后，之前选中的原子组失效
    u = mda.Universe('prod.tpr','prod.xtc')
    u.trajectory[frame]
    #water_O = u.atoms[indices1] #按照原子序号（index）选中原子；u.atoms[]既可以选中单个原子（方括号中只有一个数），又可以创建原子组。
    iceb_O = u.atoms[indices2] 
    newseg = u.add_Segment(segid='seg_iceb_O') # Adding a Segment to a Universe
    iceb_O.residues.segments = newseg # reset the Segment for iceboundary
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
    # 分析当前帧的氢键环
    d_a_pairs = []
    for result in hbonds.results.hbonds: # [frame, donor_index, hydrogen_index, acceptor_index, DA_distance, DHA_angle]
        d_a_pairs.append([result[1].astype(int),result[3].astype(int)])
    # 构建氢键网络图
    G = nx.Graph()
    for d_a in d_a_pairs:
        G.add_edge(d_a[0], d_a[1])
    # 查找所有环结构
    ring5s = []
    ring6s = []
    ring7s = []
    for ring in nx.simple_cycles(G, length_bound=6):
        if len(ring)==5:
            ring5s.append(ring)
        elif len(ring)==6:
            ring6s.append(ring)
        elif len(ring)==7:
            ring7s.append(ring)
    print(frame, len(ring5s), len(ring6s))
    return frame, u.trajectory.time, len(ring5s), len(ring6s)

if __name__ == '__main__': 
    u = mda.Universe('prod.tpr','prod.xtc')
    # cage_O.write("cage_0.gromacs",name="cage_O")
    # other_O.write("other_0.gromacs",name="other_O")
    frame_values = [_.frame for _ in u.trajectory[0:-1:1]] # 将帧数形成array,作为后面并行函数的输入
    del u
    pool = Pool(72)
    rings_all_frames = pool.map_async(detect_rings, frame_values)
    pool.close()
    pool.join()
    _rings_all_frames = rings_all_frames.get()
    with open('rings.txt', 'w') as file:
        for sublist in _rings_all_frames:
            for item in sublist:
                file.write(f'{item} ')
                #print(item, end=' ')
            file.write(f'\n')   
            #print( )
    print('i love u')