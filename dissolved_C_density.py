import MDAnalysis as mda
from MDAnalysis.lib.distances import capped_distance
import numpy as np
from multiprocessing import Pool
import os
from MDAnalysis.lib.distances import minimize_vectors
import math

# ================= 1. 用户配置区域 =================
# 文件路径
GRO_FILE = 'prod.tpr'
XTC_FILE = 'prod.xtc'
OUTPUT_FILE = 'water_classification_and_C_density.txt'

# 并行设置
START_FRAME = 0
END_FRAME = -1
STEP = 100
N_CORES = 72

# 原子选择字符串
C_SELECTION = "name CH401"        # 溶质C原子
WATER_SELECTION = "name OW"   # 水分子(通常选氧原子)

# 物理常数
VOL_PER_WATER = 29.92         # 单个液态水分子的体积 (A^3)
C_CUTOFF = 5.5                # 判定C溶解的搜索半径 (A)
C_NEIGHBOR_THRESH = 10        # 判定C溶解的水分子数量阈值

# ================= 2. F4 计算函数 (请在此处填写逻辑) =================
def pbc_distance_vector(atom1, atom2, box):
    vector = atom1 - atom2
    # 应用 PBC 最小化位移
    min_vector = minimize_vectors(vector, box)
    distance = np.linalg.norm(min_vector)
    # vector = vectors[0] #向量 (从atom2指向atom1)
    return distance, min_vector
    
def cal_dihedral(ref_H, ref_O, neighbouring_O, neighbouring_H, box):
    ab = pbc_distance_vector(ref_O.position, ref_H.position, box)[1]
    bc = pbc_distance_vector(neighbouring_O.position, ref_O.position, box)[1]
    cd = pbc_distance_vector(neighbouring_H.position, neighbouring_O.position, box)[1]   
    n1 = np.cross(ab, bc) #向量叉乘求法向量
    n2 = np.cross(bc, cd)
    magnitude_n1 = np.linalg.norm(n1)
    magnitude_n2 = np.linalg.norm(n2)
    dot_product = np.dot(n1, n2)
    costheta = dot_product / (magnitude_n1 * magnitude_n2)
    costheta_ = round(costheta, 5)
    theta = math.acos(costheta_) # 结果是弧度
    return theta
    
def cal_F4(u, frame_index):
    u.trajectory[frame_index]
    # 获取水分子原子组
    water_atoms = u.select_atoms(WATER_SELECTION)
    indices2 = water_atoms.indices
    n_waters = len(water_atoms)
    
    # 初始化 F4 数组
    f4_array = np.zeros(n_waters)
    water_O = u.atoms[indices2]
    #waterb_O = water_O.select_atoms('around 6.53 global group iceb_O', iceb_O = iceb_O, updating = True)  # 从原子组用选择语句创建新原子组时，选择语句中出现的原子组要前置global
    F4s_2 = []
    for ii,ref_O in enumerate(water_O):
        ref_H1 = u.atoms[ref_O.index+1]
        ref_H2 = u.atoms[ref_O.index+2]
        ag_1 = mda.AtomGroup([ref_O]) # 新建只包含一个原子的组，为了适应下面的select-distance函数
        neighbouring_waters_1 = u.select_atoms('name OW and around 3.5 group ag_1', ag_1 = ag_1, updating = True) # AtomGroups can be created from a selection
        if len(neighbouring_waters_1) >= 2: 
            q = 0
            for i in range(0, len(neighbouring_waters_1)):
                neighbouring_O = neighbouring_waters_1[i] # three_waters_1是MDAnalysis中的AtomGroups,可以索引到单个原子，索引以0开始
                neighbouring_H1 = u.atoms[neighbouring_O.index+1]
                neighbouring_H2 = u.atoms[neighbouring_O.index+2]
                distance1 = pbc_distance_vector(ref_H1.position, neighbouring_H1.position, u.dimensions)[0]
                distance2 = pbc_distance_vector(ref_H1.position, neighbouring_H2.position, u.dimensions)[0]
                distance3 = pbc_distance_vector(ref_H2.position, neighbouring_H1.position, u.dimensions)[0]
                distance4 = pbc_distance_vector(ref_H2.position, neighbouring_H2.position, u.dimensions)[0]
                _max = max (distance1, distance2, distance3, distance4) 
                if _max == distance1:
                    ref_H = ref_H1
                    neighbouring_H = neighbouring_H1
                elif _max == distance2:
                    ref_H = ref_H1
                    neighbouring_H = neighbouring_H2
                elif _max == distance3:
                    ref_H = ref_H2
                    neighbouring_H = neighbouring_H1
                else:
                    ref_H = ref_H2
                    neighbouring_H = neighbouring_H2
                theta1 = cal_dihedral(ref_H, ref_O, neighbouring_O, neighbouring_H, u.dimensions)
                q = q + math.cos(3 * theta1)
            F4_2 = q/len(neighbouring_waters_1)
            f4_array[ii] = F4_2
    return f4_array

# ================= 3. 主分析逻辑 (通常无需修改) =================

def analyze_single_frame(frame_idx):
    """
    单个核心处理函数
    """
    try:
        # 1. 独立加载 Universe (避免多进程锁冲突)
        u = mda.Universe(GRO_FILE, XTC_FILE)
        u.trajectory[frame_idx]
    except Exception as e:
        print(f"Frame {frame_idx} 读取错误: {e}")
        return None

    # 2. 调用用户自定义函数计算 F4
    try:
        f4_values = cal_F4(u, frame_idx)
    except Exception as e:
        print(f"Frame {frame_idx} F4计算出错: {e}")
        return None

    # 3. 按照 F4 值对水分子进行分类
    # 冰: F4 < -0.25
    mask_ice = f4_values < -0.15
    
    # 液态水: -0.25 < F4 < 0.1 (注意：原文是大于-0.25且小于0.1)
    mask_liquid = (f4_values >= -0.15) & (f4_values <= 0.35)
    
    # 水合物: F4 > 0.4
    mask_hydrate = f4_values > 0.35
    
    # 其他: 剩下的 (即 0.1 <= F4 <= 0.4)
    mask_other = ~(mask_ice | mask_liquid | mask_hydrate)
    
    # 统计各组分数量
    n_ice = np.sum(mask_ice)
    n_liquid = np.sum(mask_liquid)
    n_hydrate = np.sum(mask_hydrate)
    n_other = np.sum(mask_other)
    
    # 4. 计算溶解 C 原子的密度
    # 分母：液态水的体积
    vol_liquid = n_liquid * VOL_PER_WATER
    
    density = 0.0
    n_dissolved_c = 0
    
    # 只有当存在液态水且存在 C 原子时才计算
    c_atoms = u.select_atoms(C_SELECTION)
    if n_liquid > 0 and len(c_atoms) > 0:
        water_atoms = u.select_atoms(WATER_SELECTION)
        
        # 提取被标记为“液态”的水分子的坐标
        # 注意：f4_array 的顺序对应 water_atoms 的顺序
        liq_water_positions = water_atoms.positions
        
        # 计算 C 原子周围有多少个“液态水”
        # 使用 capped_distance 快速查找
        pairs = capped_distance(
            c_atoms.positions,
            liq_water_positions,
            max_cutoff=C_CUTOFF,
            box=u.dimensions,
            return_distances=False
        )
        
        if len(pairs) > 0:
            c_indices = pairs[:, 0]
            # 统计每个 C 周围的液态水邻居数
            neighbor_counts = np.bincount(c_indices, minlength=len(c_atoms))
            # 判定溶解
            n_dissolved_c = np.sum(neighbor_counts > C_NEIGHBOR_THRESH)
            
        # 计算密度
        if vol_liquid > 1e-6:
            density = n_dissolved_c / vol_liquid

    return (frame_idx, u.trajectory.time, n_ice, n_liquid, n_hydrate, n_other, n_dissolved_c, vol_liquid, density)

if __name__ == "__main__":
    print(f"=== 开始分析 ===")
    print(f"分类标准:")
    print(f"  [Ice]      : F4 < -0.25")
    print(f"  [Liquid]   : -0.25 < F4 < 0.1")
    print(f"  [Hydrate]  : F4 > 0.4")
    print(f"  [Other]    : 0.1 <= F4 <= 0.4")
    
    # 初始化获取总帧数
    u_init = mda.Universe(GRO_FILE, XTC_FILE)
    total_frames = u_init.trajectory.n_frames
    stop = total_frames if END_FRAME == -1 else END_FRAME
    frame_list = list(range(START_FRAME, stop, STEP))
    
    print(f"总帧数: {len(frame_list)}")
    print(f"并行核心: {N_CORES}")

    # 并行计算
    with Pool(processes=N_CORES) as pool:
        results = pool.map(analyze_single_frame, frame_list)

    # 过滤无效结果并排序
    results = [r for r in results if r is not None]
    results.sort(key=lambda x: x[0])

    # 保存结果
    header = "Frame\tTime\tN_Ice\tN_Liquid\tN_Hydrate\tN_Other\tN_Dissolved_C\tVol_Liquid(A^3)\tDensity(atoms/A^3)"
    
    with open(OUTPUT_FILE, 'w') as f:
        f.write(header + "\n")
        for res in results:
            # 解包结果
            frame, time, ice, liq, hyd, oth, diss_c, vol, dens = res
            
            line = f"{frame}\t{time}\t{ice}\t{liq}\t{hyd}\t{oth}\t{diss_c}\t{vol:.4f}\t{dens:.6f}\n"
            f.write(line)

    print(f"\n分析完成！数据已保存至: {OUTPUT_FILE}")