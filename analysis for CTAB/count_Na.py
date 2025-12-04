import MDAnalysis as mda
from MDAnalysis.analysis import rdf
import matplotlib.pyplot as plt
import multiprocessing
from multiprocessing import Pool
import numpy as np
import MDAnalysis.analysis.msd as msd

def cal_num_Na(frame_index):
    u = mda.Universe('prod.tpr','prod.xtc')
    u.trajectory[frame_index] # sets the Universe to point to that frame until the timestep next changes;之前选中的原子组中的原子位置也会更新(前提是选中原子的宇宙没被更改或删除)。
    Na = u.select_atoms('name NA1 and around 6.5 resname MON')
    print(frame_index, u.trajectory.time)
    return frame_index, u.trajectory.time, len(Na)

if __name__ == '__main__': 
    u = mda.Universe('prod.tpr','prod.xtc')
    frame_values = [_.frame for _ in u.trajectory[0:50001:10]]
    del u
    pool = Pool(72)
    num_C_all_frames = pool.map_async(cal_num_Na, frame_values)
    pool.close()
    pool.join()
    _num_C_all_frames = num_C_all_frames.get()
    
    
    with open('count_Na.txt', 'w') as f:
        # 写入列标题
        f.write("Frame\tTime\tPosition\tValue\n")
        for frame_result in _num_C_all_frames:
            frame_num = frame_result[0]
            time_val = frame_result[1]
            values = frame_result[2]
            f.write(f"{frame_num}\t{time_val}\t{values}\n")
    print('i love u')