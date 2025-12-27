import numpy as np
import MDAnalysis as mda
from MDAnalysis.analysis.hydrogenbonds.hbond_analysis import HydrogenBondAnalysis as HBA
from MDAnalysis.analysis import distances
from multiprocessing import Pool
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

class WaterAnalyzer:
    def __init__(self, topology, trajectory, residue_range=(1057, 1152)):
        """
        初始化分析器
        
        Parameters:
        -----------
        topology : str
            拓扑文件路径
        trajectory : str
            轨迹文件路径
        residue_range : tuple
            残基范围 (start, end)
        """
        # 加载轨迹
        print("加载轨迹...")
        self.u = mda.Universe(topology, trajectory)
        
        # 选择残基1057-1152的水分子
        self.residue_range = residue_range
        self.water_selection = f"resid {residue_range[0]}:{residue_range[1]} and name OW"
        self.water_selection_H = f"resid {residue_range[0]}:{residue_range[1]} and name HW1 HW2"
        self.selected_waters = self.u.select_atoms(self.water_selection)
        self.selected_waters_H = self.u.select_atoms(self.water_selection_H)
        
        # 获取所有水分子（用于氢键计算）
        self.all_waters = self.u.select_atoms("name OW")
        
        # 存储初始结构信息
        self.initial_frame_data = {}
        self.water_classes = {}  # 存储每个水分子的类别
        
        print(f"轨迹中共有 {len(self.all_waters)} 个水分子")
        print(f"选定 {len(self.selected_waters)} 个水分子 (残基 {residue_range[0]}-{residue_range[1]})")
        print(f"轨迹总帧数: {len(self.u.trajectory)}")
        
        # 氢键分析的原子组
        self.donor_atoms = self.u.select_atoms("name HW1 HW2")
        self.acceptor_atoms = self.u.select_atoms("name OW")
    
    def calculate_hydrogen_bonds(self, frame_idx):
        """使用MDAnalysis的HydrogenBondAnalysis计算氢键"""
        # 设置当前帧
        self.u.trajectory[frame_idx]
        
        # 获取选定水分子的氧原子索引
        selected_oxygen_indices = set(water.index for water in self.selected_waters)
        
        # 创建氢键分析对象
        hbonds = HBA(
            universe=self.u,
            donors_sel="name OW",  # 给体：水分子氧（连接到氢）
            hydrogens_sel="name HW1 HW2",  # 氢原子
            acceptors_sel="name OW",  # 受体：水分子氧
            d_a_cutoff=3.5,  # 氧-氧距离 cutoff
            d_h_a_angle_cutoff=150,  # D-H-A角度 cutoff
            update_selections=False
        )
        
        # 运行氢键分析
        hbonds.run(start=frame_idx, stop=frame_idx+1, verbose=False)
        
        # 统计每个选定水分子的氢键数
        hbond_counts = {water.index: 0 for water in self.selected_waters}
        h_hbond_counts = {water_H.index: 0 for water_H in self.selected_waters_H}
        
        # 遍历氢键结果
        if len(hbonds.hbonds) > 0:
            # hbonds.hbonds格式: [frame, donor_index, hydrogen_index, acceptor_index, distance, angle]
            for hbond in hbonds.hbonds:
                donor_idx = int(hbond[1])  # 给体氧原子索引
                h_idx = int(hbond[2])
                acceptor_idx = int(hbond[3])  # 受体氧原子索引
                
                # 如果给体氧在选定水分子中
                if donor_idx in selected_oxygen_indices:
                    hbond_counts[donor_idx] += 1
                    h_hbond_counts[h_idx] += 1
                
                # 如果受体氧在选定水分子中
                if acceptor_idx in selected_oxygen_indices:
                    hbond_counts[acceptor_idx] += 1
        self.u.trajectory[frame_idx]
        return hbond_counts,h_hbond_counts
    
    def calculate_oh_vectors(self, water):
        """计算水分子的OH矢量"""
        # 获取水分子的氢原子
        h1 = self.u.select_atoms(f"resid {water.resid} and name HW1")[0]
        h2 = self.u.select_atoms(f"resid {water.resid} and name HW2")[0]
        
        # 计算OH矢量
        oh1 = h1.position - water.position
        oh2 = h2.position - water.position
        
        # 归一化
        oh1_norm = oh1 / np.linalg.norm(oh1)
        oh2_norm = oh2 / np.linalg.norm(oh2)
        
        return oh1_norm, oh2_norm
        
    def classify_waters(self,start_frame):
        """在第0帧对选定水分子进行分类"""
        print("\n在第0帧对选定水分子进行分类...")
        
        # 先设置到第0帧
        self.u.trajectory[start_frame]
        
        # 计算氢键数
        hbond_counts, h_hbond_counts = self.calculate_hydrogen_bonds(start_frame)
        
        # 输出氢键数分布用于调试
        hbond_values = list(hbond_counts.values())
        unique_counts = np.unique(hbond_values)
        print(f"氢键数分布: {dict(zip(*np.unique(hbond_values, return_counts=True)))}")
        print(f"平均氢键数: {np.mean(hbond_values):.2f}")
        print(f"最小氢键数: {np.min(hbond_values)}")
        print(f"最大氢键数: {np.max(hbond_values)}")
        
        # 创建字典来存储各类的水分子残基号
        class_residues = {1: [], 2: [], 3: [], 4: []}
        
        # 存储初始信息并分类
        for water in self.selected_waters:
            water_idx = water.index
            
            # 存储初始位置
            self.initial_frame_data[water_idx] = {
                'position': water.position.copy(),
                'dipole': None,
                'resid': water.resid,
                'initial_hbonds': hbond_counts[water_idx]
            }
            
            # 计算偶极矩矢量（从氧指向两个氢的中点）
            h1 = self.u.select_atoms(f"resid {water.resid} and name HW1")[0]
            h2 = self.u.select_atoms(f"resid {water.resid} and name HW2")[0]
            h_mid = (h1.position + h2.position) / 2
            dipole_vec = h_mid - water.position
            dipole_norm = dipole_vec / np.linalg.norm(dipole_vec)
            self.initial_frame_data[water_idx]['dipole'] = dipole_norm
            
            # 获取氢键数
            hbonds = hbond_counts[water_idx]
            oh1_hbonds = h_hbond_counts[water_idx+1]
            oh2_hbonds = h_hbond_counts[water_idx+2]
            # 分类（根据您的描述调整阈值）
            if hbonds == 4.0:  # 第一类：4个氢键
                # 计算OH矢量
                self.water_classes[water_idx] = 1
                class_residues[1].append(water.resid)
            elif hbonds == 3.0:  # 3个氢键                
                if oh1_hbonds == 1 and oh2_hbonds == 1:
                    # 第二类：DDA
                    self.water_classes[water_idx] = 2
                    class_residues[2].append(water.resid)
                else:
                    # 第三类：DAA
                    self.water_classes[water_idx] = 3
                    class_residues[3].append(water.resid)
            else:
                # 第四类：氢键数较少
                self.water_classes[water_idx] = 4
                class_residues[4].append(water.resid)
        
        # 统计各类水分子数量
        class_counts = {1: 0, 2: 0, 3: 0, 4: 0}
        for cls in self.water_classes.values():
            class_counts[cls] += 1
        
        print(f"\n分类结果：")
        print(f"  第一类（DDAA）: {class_counts[1]} 个")
        print(f"  第二类（DAA）: {class_counts[2]} 个")
        print(f"  第三类（DDA）: {class_counts[3]} 个")
        print(f"  第四类（DA）: {class_counts[4]} 个")
        
        # 计算并打印各类的平均氢键数
        for cls in [1, 2, 3, 4]:
            class_hbonds = [hbond_counts[idx] for idx, c in self.water_classes.items() if c == cls]
            if len(class_hbonds) > 0:
                print(f"  第{cls}类平均氢键数: {np.mean(class_hbonds):.2f}")
        
        # 打印各类水分子的残基号
        print(f"\n各类水分子残基号：")
        for cls in [1, 2, 3, 4]:
            if class_residues[cls]:
                # 排序并去重
                sorted_residues = sorted(set(class_residues[cls]))
                # 将列表分成多行显示，每行显示20个残基号
                print(f"  第{cls}类残基号 ({len(sorted_residues)}个):")
                for i in range(0, len(sorted_residues), 20):
                    line_residues = sorted_residues[i:i+20]
                    print(f"    {line_residues}")
            else:
                print(f"  第{cls}类: 无水分子")
        
        return class_counts
    
    # def classify_waters(self,start_frame):
        # """在第0帧对选定水分子进行分类"""
        # print("\n在第0帧对选定水分子进行分类...")
        
        # # 先设置到第0帧
        # self.u.trajectory[start_frame]
        # # 计算氢键数
        # hbond_counts = self.calculate_hydrogen_bonds(start_frame)
        
        # # 输出氢键数分布用于调试
        # hbond_values = list(hbond_counts.values())
        # unique_counts = np.unique(hbond_values)
        # print(f"氢键数分布: {dict(zip(*np.unique(hbond_values, return_counts=True)))}")
        # print(f"平均氢键数: {np.mean(hbond_values):.2f}")
        # print(f"最小氢键数: {np.min(hbond_values)}")
        # print(f"最大氢键数: {np.max(hbond_values)}")
        
        # # 存储初始信息并分类
        # for water in self.selected_waters:
            # water_idx = water.index
            
            # # 存储初始位置
            # self.initial_frame_data[water_idx] = {
                # 'position': water.position.copy(),
                # 'dipole': None,
                # 'resid': water.resid,
                # 'initial_hbonds': hbond_counts[water_idx]
            # }
            
            # # 计算偶极矩矢量（从氧指向两个氢的中点）
            # h1 = self.u.select_atoms(f"resid {water.resid} and name HW1")[0]
            # h2 = self.u.select_atoms(f"resid {water.resid} and name HW2")[0]
            # h_mid = (h1.position + h2.position) / 2
            # dipole_vec = h_mid - water.position
            # dipole_norm = dipole_vec / np.linalg.norm(dipole_vec)
            # self.initial_frame_data[water_idx]['dipole'] = dipole_norm
            
            # # 获取氢键数
            # hbonds = hbond_counts[water_idx]
            
            # # 分类（根据您的描述调整阈值）
            # if hbonds >= 3.5:  # 第一类：大约4个氢键
                # # 计算OH矢量
                # oh1, oh2 = self.calculate_oh_vectors(water)
                
                # # 检查是否有OH矢量接近z轴正向
                # z_axis = np.array([0, 0, 1])
                # oh1_z_angle = np.degrees(np.arccos(np.clip(np.dot(oh1, z_axis), -1, 1)))
                # oh2_z_angle = np.degrees(np.arccos(np.clip(np.dot(oh2, z_axis), -1, 1)))
                
                # # 检查OH矢量是否指向z轴正向（与z轴夹角小，且z分量>0）
                # is_oh1_pointing_up = (oh1_z_angle < 30) and (oh1[2] > 0)
                # is_oh2_pointing_up = (oh2_z_angle < 30) and (oh2[2] > 0)
                
                # if is_oh1_pointing_up or is_oh2_pointing_up:
                    # # 第二类：大约3个氢键，且有一个OH指向z轴正向
                    # self.water_classes[water_idx] = 2
                # else:
                    # # 第一类：大约4个氢键，但没有OH指向z轴正向
                    # self.water_classes[water_idx] = 1
            # elif hbonds >= 2.5:  # 大约3个氢键
                # # 计算OH矢量
                # oh1, oh2 = self.calculate_oh_vectors(water)
                
                # # 检查是否有OH矢量接近z轴正向
                # z_axis = np.array([0, 0, 1])
                # oh1_z_angle = np.degrees(np.arccos(np.clip(np.dot(oh1, z_axis), -1, 1)))
                # oh2_z_angle = np.degrees(np.arccos(np.clip(np.dot(oh2, z_axis), -1, 1)))
                
                # # 检查OH矢量是否指向z轴正向（与z轴夹角小，且z分量>0）
                # is_oh1_pointing_up = (oh1_z_angle < 30) and (oh1[2] > 0)
                # is_oh2_pointing_up = (oh2_z_angle < 30) and (oh2[2] > 0)
                
                # if is_oh1_pointing_up or is_oh2_pointing_up:
                    # # 第二类：大约3个氢键，且有一个OH指向z轴正向
                    # self.water_classes[water_idx] = 2
                # else:
                    # # 第三类：大约3个氢键，但不是第二类
                    # self.water_classes[water_idx] = 3
            # else:
                # # 第三类：氢键数较少
                # self.water_classes[water_idx] = 3
        
        # # 统计各类水分子数量
        # class_counts = {1: 0, 2: 0, 3: 0}
        # for cls in self.water_classes.values():
            # class_counts[cls] += 1
        
        # print(f"\n分类结果：")
        # print(f"  第一类（约4个氢键）: {class_counts[1]} 个")
        # print(f"  第二类（约3个氢键，OH指向z正向）: {class_counts[2]} 个")
        # print(f"  第三类（其他）: {class_counts[3]} 个")
        
        # # 计算并打印各类的平均氢键数
        # for cls in [1, 2, 3]:
            # class_hbonds = [hbond_counts[idx] for idx, c in self.water_classes.items() if c == cls]
            # if len(class_hbonds) > 0:
                # print(f"  第{cls}类平均氢键数: {np.mean(class_hbonds):.2f}")
        
        # return class_counts
    
    def analyze_frame(self, frame_idx):
        """分析单帧"""
        # 设置当前帧
        self.u.trajectory[frame_idx]
        # 初始化结果
        results = {
            'frame': frame_idx,
            'time': self.u.trajectory.time,
            'hbonds': {1: [], 2: [], 3: [], 4: []},
            'position_dev': {1: [], 2: [], 3: [], 4: []},
            'dipole_angle': {1: [], 2: [], 3: [], 4: []}
        }
        
        # 计算当前帧的氢键
        hbond_counts = self.calculate_hydrogen_bonds(frame_idx)[0]
        # 分析每个选定水分子
        for water in self.selected_waters:
            water_idx = water.index
            water_class = self.water_classes.get(water_idx, 3)
            
            if water_class not in [1, 2, 3, 4]:
                continue
            
            # 1. 氢键数
            results['hbonds'][water_class].append(hbond_counts[water_idx])
            
            # 2. 位置偏离（与第0帧比较）
            init_pos = self.initial_frame_data[water_idx]['position']
            curr_pos = water.position
            pos_dev = np.linalg.norm(curr_pos - init_pos)
            
            results['position_dev'][water_class].append(pos_dev)
            
            # 3. 偶极矩角度偏离（与第0帧比较）
            # 计算当前帧的偶极矩
            h1 = self.u.select_atoms(f"resid {water.resid} and name HW1")[0]
            h2 = self.u.select_atoms(f"resid {water.resid} and name HW2")[0]
            h_mid = (h1.position + h2.position) / 2
            dipole_vec = h_mid - water.position
            
            if np.linalg.norm(dipole_vec) > 0:
                dipole_norm = dipole_vec / np.linalg.norm(dipole_vec)
                init_dipole = self.initial_frame_data[water_idx]['dipole']
                
                # 计算角度偏离
                cos_angle = np.dot(dipole_norm, init_dipole)
                cos_angle = np.clip(cos_angle, -1, 1)
                angle = np.degrees(np.arccos(cos_angle))
                results['dipole_angle'][water_class].append(angle)
            else:
                results['dipole_angle'][water_class].append(0.0)
        
        return results
    
    def parallel_analysis(self, start_frame=0, stop_frame=None, step=1, n_workers=1):
        """
        并行分析轨迹
        
        Parameters:
        -----------
        start_frame : int
            起始帧索引
        stop_frame : int or None
            结束帧索引（不包括），None表示到最后一帧
        step : int
            步长，每隔step帧分析一次
        n_workers : int
            并行工作进程数
        """
        print("开始分析轨迹...")
        
        # 获取总帧数
        n_frames = len(self.u.trajectory)
        
        # 设置结束帧
        if stop_frame is None:
            stop_frame = n_frames
        elif stop_frame > n_frames:
            print(f"警告: stop_frame({stop_frame})大于总帧数({n_frames})，将使用总帧数")
            stop_frame = n_frames
        
        # 准备帧索引列表
        frame_indices = list(range(start_frame, stop_frame, step))
        
        print(f"分析范围: 第{start_frame}帧到第{stop_frame-1}帧，步长{step}")
        print(f"共分析 {len(frame_indices)} 帧")
        
        # 如果帧数较少，不使用并行
        if len(frame_indices) < 10 or n_workers <= 1:
            print("使用串行分析...")
            results = []
            for frame_idx in tqdm(frame_indices, desc="分析进度"):
                results.append(self.analyze_frame(frame_idx))
        else:
            # 使用多进程并行处理
            print(f"使用 {n_workers} 个进程并行分析...")
            pool = Pool(72)
            results = pool.map_async(self.analyze_frame, frame_indices)
            pool.close()
            pool.join()
            _results=results.get()
            # with mp.Pool(processes=n_workers) as pool:
                # results = list(tqdm(pool.map_async(self.analyze_frame, frame_indices), 
                                  # total=len(frame_indices), desc="分析进度"))
        
        return _results
    
    def calculate_statistics(self, results):
        """计算统计结果"""
        # 初始化存储结构
        stats = {
            'time': [],
            'frame': [],
            'hbonds_mean': {1: [], 2: [], 3: [], 4: []},
            'pos_dev_mean': {1: [], 2: [], 3: [], 4: []},
            'pos_dev_std': {1: [], 2: [], 3: [], 4: []},
            'dipole_mean': {1: [], 2: [], 3: [], 4: []},
            'dipole_std': {1: [], 2: [], 3: [], 4: []}
        }
        
        for frame_result in results:
            stats['time'].append(frame_result['time'])
            stats['frame'].append(frame_result['frame'])
            
            for cls in [1, 2, 3, 4]:
                # 氢键平均数
                if frame_result['hbonds'][cls]:
                    stats['hbonds_mean'][cls].append(np.mean(frame_result['hbonds'][cls]))
                else:
                    stats['hbonds_mean'][cls].append(0)
                
                # 位置偏离统计
                if frame_result['position_dev'][cls]:
                    stats['pos_dev_mean'][cls].append(np.mean(frame_result['position_dev'][cls]))
                    stats['pos_dev_std'][cls].append(np.std(frame_result['position_dev'][cls]))
                else:
                    stats['pos_dev_mean'][cls].append(0)
                    stats['pos_dev_std'][cls].append(0)
                
                # 偶极矩角度统计
                if frame_result['dipole_angle'][cls]:
                    stats['dipole_mean'][cls].append(np.mean(frame_result['dipole_angle'][cls]))
                    stats['dipole_std'][cls].append(np.std(frame_result['dipole_angle'][cls]))
                else:
                    stats['dipole_mean'][cls].append(0)
                    stats['dipole_std'][cls].append(0)
        
        return stats
    
    def save_results(self, stats, output_prefix="water_analysis"):
        """保存结果到文件"""
        n_frames = len(stats['time'])
        
        # 1. 氢键数结果
        with open(f"{output_prefix}_hbonds.dat", 'w') as f:
            f.write("# 时间(ps) 帧数 第一类平均氢键数 第二类平均氢键数 第三类平均氢键数\n")
            for i in range(n_frames):
                f.write(f"{stats['time'][i]:.3f} {stats['frame'][i]} "
                       f"{stats['hbonds_mean'][1][i]:.3f} "
                       f"{stats['hbonds_mean'][2][i]:.3f} "
                       f"{stats['hbonds_mean'][3][i]:.3f} "
                       f"{stats['hbonds_mean'][4][i]:.3f}\n")
        
        # 2. 位置偏离结果
        with open(f"{output_prefix}_position.dat", 'w') as f:
            f.write("# 时间(ps) 帧数 第一类位置偏离(平均值) 第一类位置偏离(偏差) "
                   f"第二类位置偏离(平均值) 第二类位置偏离(偏差) "
                   f"第三类位置偏离(平均值) 第三类位置偏离(偏差)\n")
            for i in range(n_frames):
                f.write(f"{stats['time'][i]:.3f} {stats['frame'][i]} "
                       f"{stats['pos_dev_mean'][1][i]:.6f} {stats['pos_dev_std'][1][i]:.6f} "
                       f"{stats['pos_dev_mean'][2][i]:.6f} {stats['pos_dev_std'][2][i]:.6f} "
                       f"{stats['pos_dev_mean'][3][i]:.6f} {stats['pos_dev_std'][3][i]:.6f} "
                       f"{stats['pos_dev_mean'][4][i]:.6f} {stats['pos_dev_std'][4][i]:.6f}\n")
        
        # 3. 偶极矩角度偏离结果
        with open(f"{output_prefix}_dipole.dat", 'w') as f:
            f.write("# 时间(ps) 帧数 第一类角度偏离(平均值) 第一类角度偏离(偏差) "
                   f"第二类角度偏离(平均值) 第二类角度偏离(偏差) "
                   f"第三类角度偏离(平均值) 第三类角度偏离(偏差)\n")
            for i in range(n_frames):
                f.write(f"{stats['time'][i]:.3f} {stats['frame'][i]} "
                       f"{stats['dipole_mean'][1][i]:.6f} {stats['dipole_std'][1][i]:.6f} "
                       f"{stats['dipole_mean'][2][i]:.6f} {stats['dipole_std'][2][i]:.6f} "
                       f"{stats['dipole_mean'][3][i]:.6f} {stats['dipole_std'][3][i]:.6f} "
                       f"{stats['dipole_mean'][4][i]:.6f} {stats['dipole_std'][4][i]:.6f}\n")
        
        print(f"\n结果已保存到：")
        print(f"  {output_prefix}_hbonds.dat")
        print(f"  {output_prefix}_position.dat")
        print(f"  {output_prefix}_dipole.dat")
        
        # 打印一些统计摘要
        print(f"\n统计摘要:")
        print(f"总分析帧数: {n_frames}")
        print(f"时间范围: {stats['time'][0]:.2f} - {stats['time'][-1]:.2f} ps")
        
        for cls in [1, 2, 3, 4]:
            if len(stats['hbonds_mean'][cls]) > 0:
                avg_hbonds = np.mean(stats['hbonds_mean'][cls])
                avg_pos = np.mean(stats['pos_dev_mean'][cls]) if stats['pos_dev_mean'][cls][0] != 0 else 0
                avg_dipole = np.mean(stats['dipole_mean'][cls]) if stats['dipole_mean'][cls][0] != 0 else 0
                
                print(f"\n第{cls}类水分子:")
                print(f"  平均氢键数: {avg_hbonds:.2f}")
                if avg_pos > 0:
                    print(f"  平均位置偏离: {avg_pos:.6f} Å")
                    print(f"  平均偶极角偏离: {avg_dipole:.6f} 度")

def main():
    # 配置参数
    topology_file = "prod_python.tpr"  # 替换为你的拓扑文件
    trajectory_file = "prod_python.xtc"  # 替换为你的轨迹文件
    residue_range = (1057, 1152)  # 残基范围
    start_frame=0
    stop_frame=10000
    step=1
    
    # 创建分析器
    analyzer = WaterAnalyzer(topology_file, trajectory_file, residue_range)
    
    # 在第0帧分类水分子
    analyzer.classify_waters(start_frame)
    
    # 分析轨迹
    print("\n开始分析轨迹...")
    results = analyzer.parallel_analysis(
        start_frame, 
        stop_frame,  # 先分析前100帧测试
        step, 
        n_workers=72
    )
    
    # 计算统计结果
    stats = analyzer.calculate_statistics(results)
    
    # 保存结果
    analyzer.save_results(stats, output_prefix="water_analysis")
    
    print("\n分析完成！")

if __name__ == "__main__":
    main()