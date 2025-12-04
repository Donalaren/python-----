import MDAnalysis as mda
from MDAnalysis.analysis.hydrogenbonds import HydrogenBondAnalysis
import networkx as nx
import numpy as np
from itertools import combinations
import multiprocessing
from multiprocessing import Pool

def detect_hbonds(frame): 
    u = mda.Universe('prod.tpr','NVT.gro')# 给一个建模后的初始结构，先把原子按照坐标选中
    #water_O = u.select_atoms('prop x > 91.340 or prop x < 45.920 and name OW') # 几何选择会自动考虑周期性边界条件
    iceb_O = u.select_atoms('name OW and prop z > 34.02')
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
    print(frame, len(hbonds.results.hbonds))        
    return u.trajectory.time, len(hbonds.results.hbonds)

    
###############################################################################################################
if __name__ == '__main__': 
    u = mda.Universe('prod.tpr','prod.xtc')
    # cage_O.write("cage_0.gromacs",name="cage_O")
    # other_O.write("other_0.gromacs",name="other_O")
    frame_values = [_.frame for _ in u.trajectory[0:5001:10]]
    del u
    pool = Pool(72)
    hbonds_all_frames = pool.map_async(detect_hbonds, frame_values)
    pool.close()
    pool.join()
    nhb_all_frames = hbonds_all_frames.get()
    # with open('ring_details.txt', 'w', encoding='utf-8') as f:
        # for frame_result in results:
            # # 写入帧头信息
            # f.write(f"帧号: {frame_result['frame_number']}\n")
            # f.write(f"时间: {frame_result['time']} fs\n")
            # f.write(f"找到 {len(frame_result['matched_5rings'])} 个被包含的5元环\n")
            # f.write(f"当前帧共 {frame_result['5rings']} 个5元环\n")
            # f.write("-" * 50 + "\n")
            
            # # 写入每个5元环的匹配信息
            # for idx, matched in enumerate(frame_result['matched_5rings'], 1):
                # f.write(f"{idx}. 被包含的5元环: {matched['five_ring']}\n")
                # for match in matched['matches']:
                    # f.write(f"   ▷ 包含于帧 {match[0]} 的6元环: {match[1]}\n")
                # f.write("\n")
            # f.write("=" * 50 + "\n\n")
            
    with open('hb_counts.txt', 'w', encoding='utf-8') as f:
        for frame_result in nhb_all_frames:
            f.write(f"{frame_result[0]} {frame_result[1]}\n")     
    print('i love u')
