import MDAnalysis as mda
from MDAnalysis.analysis import rdf
import matplotlib.pyplot as plt
import multiprocessing
from multiprocessing import Pool
import numpy as np
def cal_rdf_avg(frame_index):
    u = mda.Universe('prod.tpr','prod.xtc')
    u.trajectory[frame_index] # sets the Universe to point to that frame until the timestep next changes;之前选中的原子组中的原子位置也会更新(前提是选中原子的宇宙没被更改或删除)。
    water = u.select_atoms('name OW and prop z < 13 and prop z > 6.5')
    MET = u.select_atoms('name CH401', updating = True)
    """ 寻找出水中的C原子 """
    waterMET = u.atoms[[]] #定义空组
    for everyMET in MET:
        ag = mda.AtomGroup([everyMET])
        surround_O = u.select_atoms('name OW and around 5.5 group ag', ag = ag, updating = True)
        if len(surround_O) > 10:
            waterMET += everyMET
    """ 结束 """

    """ 开始计算RDF """
    irdf = rdf.InterRDF(water, water,
                    exclusion_block=(1, 1), #avoid computing the RDF to itself.
                    nbins=1250,  # default
                    range=(0.0, 25.0),  # distance in angstroms
                    )
    irdf.run(
        start=frame_index, #改这里时同步更改C原子选择时的帧数
        stop=frame_index+1,
        step=None,
    )
    """ 结束 """
    u.trajectory[frame_index]
    print(frame_index, len(waterMET))
    return frame_index, irdf.results.bins, irdf.results.rdf

if __name__ == '__main__': 
    u = mda.Universe('prod.tpr','prod.xtc')
    frame_values = [_.frame for _ in u.trajectory[14000:15001:1]]
    del u
    pool = Pool(72)
    rdf_everyframe = pool.map_async(cal_rdf_avg, frame_values)
    pool.close()
    pool.join()
    _rdf_everyframe = rdf_everyframe.get()
    all_rdf = []
    for sublist in _rdf_everyframe:
        if not np.isnan(sublist[2][0]):
            bins = sublist[1]
            all_rdf.append(sublist[2])
    avg_rdf = np.mean(np.array(all_rdf), axis=0) #对一段时间内每一帧的rdf求平均
    bin = np.arange(len(bins))
    with open('rdfo-o.txt', 'w') as file:
        for i in bin:
            file.write(f'{0.1*bins[i]} {avg_rdf[i]}')
            file.write(f'\n')
    print('i love u')