import MDAnalysis as mda
from MDAnalysis.analysis import rdf
import matplotlib.pyplot as plt
import multiprocessing
from multiprocessing import Pool
import numpy as np
import MDAnalysis.analysis.msd as msd
import subprocess

def cal_dissolved_C(frame_index):
    u = mda.Universe('prod.tpr','trajout.xtc')
    u.trajectory[frame_index] # sets the Universe to point to that frame until the timestep next changes;之前选中的原子组中的原子位置也会更新(前提是选中原子的宇宙没被更改或删除)。
    water = u.select_atoms('name OW')
    MET = u.select_atoms('name CH401 and prop z < 40', updating = True)
    """ 寻找出水中的C原子 """
    waterMET = u.atoms[[]] #定义空组
    for everyMET in MET:
        ag = mda.AtomGroup([everyMET])
        surround_O = u.select_atoms('name OW and around 5.5 group ag', ag = ag, updating = True)
        if len(surround_O) > 15:
            waterMET += everyMET
    """ 结束 """
    print(frame_index)
    return frame_index, waterMET.indices


if __name__ == '__main__': 
    u = mda.Universe('prod.tpr','trajout.xtc')
    """ 开始计算MSD """
    #u = mda.Universe('prod.tpr','trajout.xtc')
    MSD = msd.EinsteinMSD(u, select='name OW', msd_type='xyz', fft=True)
    MSD.run(
        start=0,
        stop=5001,
        step=10
    )
    nframes = MSD.n_frames
    lagtimes = np.arange(nframes)*20
    MSD.results.timeseries
    """ 结束 """

    with open('MSD_OW.txt', 'w') as f:
        for i in range(len(MSD.results.timeseries)):
            f.write(f"{lagtimes[i]} {MSD.results.timeseries[i]} \n")    
    print('i love u')
