import MDAnalysis as mda
from MDAnalysis.analysis import rdf
import matplotlib.pyplot as plt
import multiprocessing
from multiprocessing import Pool
import numpy as np
import MDAnalysis.analysis.msd as msd

def cal_num_C(frame_index):
    u = mda.Universe('prod.tpr','prod.xtc')
    u.trajectory[frame_index] # sets the Universe to point to that frame until the timestep next changes;之前选中的原子组中的原子位置也会更新(前提是选中原子的宇宙没被更改或删除)。
    water = u.select_atoms('name OW')
    MET = u.select_atoms('name CH401', updating = True)
    """ 寻找出水中的C原子 """
    waterMET = u.atoms[[]] #定义空组
    for everyMET in MET:
        ag = mda.AtomGroup([everyMET])
        surround_O = u.select_atoms('name OW and around 5.5 group ag', ag = ag, updating = True)
        if len(surround_O) > 15:
            waterMET += everyMET
    """ 结束 """
    
    n_slices = 20 
    # 获取当前帧盒子信息 
    slice_width = u.dimensions[2] / n_slices
    # 初始化本帧计数器
    slice_counts = np.zeros(n_slices, dtype=int)
    z_centers = [(i + 0.5)*slice_width for i in range(n_slices)]
    # 遍历所有甲烷
    for C in MET:
        # 确定切片索引
        slice_idx = int(C.position[2] // slice_width)
        if slice_idx > n_slices-1:
            slice_idx = slice_idx-n_slices+1
        slice_counts[slice_idx] += 1    
    print(frame_index, u.trajectory.time, len(waterMET))
    return frame_index, u.trajectory.time, len(waterMET), z_centers, slice_counts

if __name__ == '__main__': 
    u = mda.Universe('prod.tpr','prod.xtc')
    frame_values = [_.frame for _ in u.trajectory[0:50001:10]]
    del u
    pool = Pool(72)
    num_C_all_frames = pool.map_async(cal_num_C, frame_values)
    pool.close()
    pool.join()
    _num_C_all_frames = num_C_all_frames.get()
    
    with open('num_waterMET.txt', 'w') as f:
        for frame_result in _num_C_all_frames:
            f.write(f"{frame_result[0]} {frame_result[1]} {frame_result[2]}\n")
    
    with open('num_MET_clouddata.txt', 'w') as f:
        # 写入列标题
        f.write("Frame\tTime\tPosition\tValue\n")
        for frame_result in _num_C_all_frames:
            frame_num = frame_result[0]
            time_val = frame_result[1]
            positions = frame_result[3]
            values = frame_result[4]
            # 检查坐标和值列表长度是否一致
            if len(positions) != len(values):
                raise ValueError(f"帧 {frame_num} 的坐标列表({len(positions)})和值列表({len(values)})长度不一致")
            # 为每个坐标值对写入一行
            for i, pos in enumerate(positions):
                # 处理坐标格式（支持元组、列表或单个值）
                if isinstance(pos, (list, tuple)):
                    pos_str = "(" + ",".join(map(str, pos)) + ")"
                else:
                    pos_str = str(pos)
                # 写入行数据（制表符分隔）
                f.write(f"{frame_num}\t{time_val}\t{pos_str}\t{values[i]}\n")

    print('i love u')