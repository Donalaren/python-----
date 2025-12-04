import MDAnalysis as mda
from MDAnalysis.analysis.hydrogenbonds import HydrogenBondAnalysis
import networkx as nx
import numpy as np
from itertools import combinations
import multiprocessing
from multiprocessing import Pool

if __name__ == '__main__': 
    u = mda.Universe('prod.tpr','NVT.gro')# 给一个建模后的初始结构，先把原子按照坐标选中
    #water_O = u.select_atoms('prop x > 91.340 or prop x < 45.920 and name OW') # 几何选择会自动考虑周期性边界条件
    iceb_O = u.select_atoms('name OW and prop z > 34.02')
    #iceb_O = u.select_atoms('name OW and prop z > 33')
    #indices1 = water_O.indices #将组内原子序号输出为array，以便于后面根据原子序号来创建原子组
    indices2 = iceb_O.indices
    del u # 注意：删除或修改宇宙后，之前选中的原子组失效
    u = mda.Universe('prod.tpr','prod.xtc')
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
    start=0,
    stop=5001,
    step=None,
    verbose=True
    )
    '''开始计算氢键寿命'''
    tau_max = 100
    window_step = 1
    tau_frames, hbond_lifetimes = hbonds.lifetime(
    tau_max=tau_max,
    window_step=window_step
    )
    tau_times = tau_frames * u.trajectory.dt      
            
    with open('hb_lifetime.txt', 'w', encoding='utf-8') as f:
        for i, tau_time in enumerate(tau_times):
            f.write(f"{tau_time}\t{hbond_lifetimes[i]}\n")     
    print('i love u')
