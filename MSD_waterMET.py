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
    # command = "gmx trjconv -f prod.xtc -o -pbc nojump"
    # try:
        # result = subprocess.run(command, shell=True, check=True, text=True, capture_output=True)
        # print(result.stdout)  # 输出命令执行结果
    # except subprocess.CalledProcessError as e:
        # print(f"命令执行失败: {e.stderr}")  # 捕获错误信息
    u = mda.Universe('prod.tpr','trajout.xtc')
    frame_values = [_.frame for _ in u.trajectory[45000:50001:10]]
    del u
    pool = Pool(72)
    dissolved_C_all_frames = pool.map_async(cal_dissolved_C, frame_values)
    pool.close()
    pool.join()
    _dissolved_C_all_frames = dissolved_C_all_frames.get()
    u = mda.Universe('prod.tpr','trajout.xtc')
    seen = set()
    dissolved_C_group_indices = []
    for everyframe in _dissolved_C_all_frames:
        for atomindex in everyframe[1]:
            if atomindex not in seen:
                seen.add(atomindex)
                dissolved_C_group_indices.append(atomindex)
    dissolved_C_group = u.atoms[dissolved_C_group_indices]
    newseg = u.add_Segment(segid='seg_dissolved_C') # Adding a Segment to a Universe
    dissolved_C_group.residues.segments = newseg # reset the Segment for dissolved_C_group
    print(len(dissolved_C_group))
    print(len(u.select_atoms('name CH401')))
    """ 开始计算MSD """
    #u = mda.Universe('prod.tpr','trajout.xtc')
    MSD = msd.EinsteinMSD(u, select='segid seg_dissolved_C', msd_type='xyz', fft=True)
    MSD.run(
        start=45000,
        stop=50001,
        step=10
    )
    nframes = MSD.n_frames
    lagtimes = np.arange(nframes)*20
    MSD.results.timeseries
    """ 结束 """

    with open('MSD_dissolved_C.txt', 'w') as f:
        for i in range(len(MSD.results.timeseries)):
            f.write(f"{lagtimes[i]} {MSD.results.timeseries[i]} \n")    
    print('i love u')
