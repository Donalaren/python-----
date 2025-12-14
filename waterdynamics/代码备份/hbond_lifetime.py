#!/usr/bin/env python3
"""
动态选区水分子氢键寿命分析脚本
适用于GROMACS轨迹，支持MDAnalysis选择语法
支持：around, sphzone, sphlayer, cyzone, cylayer, point, prop等动态选区
考虑周期性边界条件，支持指定分析帧范围
作者：AI助手
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.integrate import simpson
import warnings
warnings.filterwarnings('ignore')
import argparse

import MDAnalysis as mda
from MDAnalysis.analysis import distances, contacts
from MDAnalysis.lib.distances import capped_distance, self_capped_distance
from tqdm import tqdm

class DynamicWaterHBondLifetime:
    """
    动态选区水分子氢键寿命分析类
    支持MDAnalysis选择语法，选区随轨迹动态更新
    """
    
    def __init__(self, topology, trajectory, dt, 
                 start_frame=None, end_frame=None, stride=1,
                 pbc=True, box=None):
        """
        初始化分析器
        
        参数:
        ----------
        topology : str
            拓扑文件路径 (.gro, .pdb, .tpr)
        trajectory : str
            轨迹文件路径 (.xtc, .trr)
        dt : float
            轨迹时间间隔 (ps/frame)
        start_frame : int, optional
            起始帧索引 (0-based)
        end_frame : int, optional
            结束帧索引 (包含)
        stride : int
            帧间隔
        pbc : bool
            是否考虑周期性边界条件
        box : array_like, optional
            自定义盒子尺寸 [a, b, c, alpha, beta, gamma]
        """
        print(f"加载轨迹: {topology}, {trajectory}")
        self.u = mda.Universe(topology, trajectory)
        
        # 设置帧范围
        self.total_frames = len(self.u.trajectory)
        self.start_frame = start_frame if start_frame is not None else 0
        self.end_frame = end_frame if end_frame is not None else self.total_frames - 1
        self.stride = stride
        
        # 计算实际分析的帧索引
        self.frame_indices = list(range(self.start_frame, 
                                        min(self.end_frame + 1, self.total_frames), 
                                        self.stride))
        self.n_frames = len(self.frame_indices)
        
        # 时间参数
        self.dt = dt
        self.total_time = (self.n_frames - 1) * dt * stride
        
        # PBC设置
        self.pbc = pbc
        self.custom_box = box
        
        # 氢键参数（默认值，可通过方法修改）
        self.d_h_cutoff = 2.5  # Å, H-A距离
        self.angle_cutoff = 150.0  # 度, D-H-A角度
        self.tau_star = 2.0  # ps, 容忍时间
        
        # 选区参数
        self.donor_selection = None
        self.acceptor_selection = None
        self.dynamic_selection = False
        
        # 存储结果
        self.hbond_matrix = None
        self.hbond_pairs = None
        self.correlation_function = None
        self.lifetime_components = None
        self.average_lifetime = None
        
        print(f"轨迹信息:")
        print(f"  总帧数: {self.total_frames}")
        print(f"  分析范围: 帧 {self.start_frame} 到 {self.end_frame} (步长 {self.stride})")
        print(f"  实际分析帧数: {self.n_frames}")
        print(f"  总分析时间: {self.total_time:.1f} ps")
        print(f"  PBC处理: {'开启' if pbc else '关闭'}")
    
    def set_hbond_criteria(self, d_h_cutoff=2.5, angle_cutoff=150.0, tau_star=2.0):
        """
        设置氢键识别标准
        """
        self.d_h_cutoff = d_h_cutoff
        self.angle_cutoff = angle_cutoff
        self.tau_star = tau_star
        print(f"氢键标准设置:")
        print(f"  H-A距离 ≤ {d_h_cutoff} Å")
        print(f"  D-H-A角度 ≥ {angle_cutoff}°")
        print(f"  容忍时间 τ* = {tau_star} ps")
            
    def set_dynamic_selections(self, donor_selection, acceptor_selection=None):
        """
        设置动态选区
        
        参数:
        ----------
        donor_selection : str
            给体选择字符串 (MDAnalysis语法)
            示例: "resname SOL and name O and around 3.5 protein"
        acceptor_selection : str, optional
            受体选择字符串，如为None则与给体相同
        """
        self.donor_selection = donor_selection
        self.acceptor_selection = acceptor_selection if acceptor_selection else donor_selection
        self.dynamic_selection = True
        
        print(f"动态选区设置:")
        print(f"  给体: {donor_selection}")
        print(f"  受体: {acceptor_selection if acceptor_selection else '与给体相同'}")
        
        # 测试选择语法
        try:
            test_ag = self.u.select_atoms(donor_selection)
            print(f"  初始帧给体原子数: {len(test_ag)}")
        except Exception as e:
            print(f"  选择语法错误: {e}")
    
    def _get_dynamic_selection_at_frame(self, frame_idx, selection_string):
        """
        在指定帧执行动态选择
        
        返回:
        ----------
        atom_group : MDAnalysis.AtomGroup
            选择的原子组
        """
        # 跳转到指定帧
        self.u.trajectory[frame_idx]
        
        # 执行选择
        return self.u.select_atoms(selection_string)
    
    def _find_water_hydrogens(self, oxygen_atoms):
        """
        找到与氧原子对应的氢原子
        对于水分子，假设每个氧原子对应两个氢原子
        """
        hydrogens = []
        donor_atoms = []  # 氧原子（给体原子）
        
        for ox in oxygen_atoms:
            # 找到与氧原子键合的氢原子
            # 这里假设拓扑中有正确的键信息
            bonded_h = []
            for bond in ox.bonds:
                for atom in bond:
                    if atom != ox and atom.element == 'H':
                        bonded_h.append(atom)
            
            # 水分子应该有两个氢原子
            if len(bonded_h) >= 2:
                # 取前两个氢原子（对于水分子）
                h1, h2 = bonded_h[:2]
                hydrogens.extend([h1, h2])
                donor_atoms.extend([ox, ox])
            elif len(bonded_h) == 1:
                # 只有一个氢原子的情况（如氢离子）
                hydrogens.append(bonded_h[0])
                donor_atoms.append(ox)
        
        return hydrogens, donor_atoms
    
    def _calculate_hbonds_frame(self, frame_idx):
        """
        计算单帧的氢键
        
        返回:
        ----------
        hbond_list : list of tuples
            氢键列表，每个元素为 (donor_oxygen_idx, acceptor_oxygen_idx)
        """
        # 获取当前帧盒子信息
        if self.pbc:
            if self.custom_box:
                box = self.custom_box
            else:
                box = self.u.dimensions
        else:
            box = None
        
        # 动态选择给体和受体氧原子
        donor_oxygens = self._get_dynamic_selection_at_frame(frame_idx, self.donor_selection)
        acceptor_oxygens = self._get_dynamic_selection_at_frame(frame_idx, self.acceptor_selection)
        
        if len(donor_oxygens) == 0 or len(acceptor_oxygens) == 0:
            return []
        
        # 找到给体氧原子对应的氢原子
        donor_hydrogens, donor_oxygen_atoms = self._find_water_hydrogens(donor_oxygens)
        
        if len(donor_hydrogens) == 0:
            return []
        
        # 获取坐标
        acceptor_pos = acceptor_oxygens.positions
        donor_h_pos = np.array([h.position for h in donor_hydrogens])
        donor_o_pos = np.array([o.position for o in donor_oxygen_atoms])
        
        # 计算所有H-A距离
        # 使用capped_distance提高效率
        pairs, distances = capped_distance(donor_h_pos, acceptor_pos,
                                          max_cutoff=self.d_h_cutoff,
                                          box=box)
        
        if len(pairs) == 0:
            return []
        
        hbond_list = []
        
        # 对每个潜在的H-A对检查角度
        for (h_idx, a_idx), d_ha in zip(pairs, distances):
            if d_ha > self.d_h_cutoff:
                continue
            
            # 获取对应的氧原子索引
            donor_o_idx = h_idx // 2  # 假设每个氧原子对应两个氢原子
            
            # 计算D-H-A角度
            d_pos = donor_o_pos[donor_o_idx]  # 给体氧原子位置
            h_pos = donor_h_pos[h_idx]        # 氢原子位置
            a_pos = acceptor_pos[a_idx]       # 受体氧原子位置
            
            # 计算向量
            dh = h_pos - d_pos
            ha = a_pos - h_pos
            
            # 归一化
            dh_norm = np.linalg.norm(dh)
            ha_norm = np.linalg.norm(ha)
            
            if dh_norm == 0 or ha_norm == 0:
                continue
            
            # 计算角度
            cos_angle = np.dot(dh, ha) / (dh_norm * ha_norm)
            # 处理数值误差
            cos_angle = np.clip(cos_angle, -1.0, 1.0)
            angle = np.degrees(np.arccos(cos_angle))
            
            if angle >= self.angle_cutoff:
                # 记录氧原子索引（而不是氢原子索引）
                donor_oxygen_atom = donor_oxygen_atoms[donor_o_idx]
                acceptor_oxygen_atom = acceptor_oxygens[a_idx]
                
                # 避免自氢键（同一个水分子）
                if donor_oxygen_atom.index != acceptor_oxygen_atom.index:
                    hbond_list.append((donor_oxygen_atom.index, acceptor_oxygen_atom.index))
        
        return list(set(hbond_list))  # 去重
    
    def run_hbond_analysis(self):
        """
        运行氢键分析，遍历所有帧
        """
        if not self.dynamic_selection:
            raise ValueError("请先设置动态选区")
        
        print(f"\n开始氢键分析...")
        print(f"  分析 {self.n_frames} 帧")
        
        # 存储所有帧的氢键
        all_hbonds = []
        
        # 使用进度条
        for i, frame_idx in enumerate(tqdm(self.frame_indices, desc="分析氢键")):
            hbonds = self._calculate_hbonds_frame(frame_idx)
            all_hbonds.append(hbonds)
            
            if i == 0:
                print(f"  第一帧氢键数: {len(hbonds)}")
        
        print(f"氢键分析完成!")
        
        # 构建氢键存在矩阵
        self._build_hbond_matrix(all_hbonds)
    
    def _build_hbond_matrix(self, all_hbonds):
        """
        构建氢键存在矩阵
        """
        print("\n构建氢键存在矩阵...")
        
        # 收集所有出现过的氢键对
        all_pairs = set()
        for hbonds in all_hbonds:
            for pair in hbonds:
                all_pairs.add(pair)
        
        self.hbond_pairs = list(all_pairs)
        n_pairs = len(self.hbond_pairs)
        
        print(f"  唯一氢键对数量: {n_pairs}")
        
        # 创建存在矩阵
        self.hbond_matrix = np.zeros((n_pairs, self.n_frames), dtype=bool)
        
        # 创建字典加速查找
        pair_to_index = {pair: i for i, pair in enumerate(self.hbond_pairs)}
        
        # 填充矩阵
        for frame_idx, hbonds in enumerate(all_hbonds):
            for pair in hbonds:
                if pair in pair_to_index:
                    self.hbond_matrix[pair_to_index[pair], frame_idx] = True
        
        # 统计信息
        hbonds_per_frame = [np.sum(self.hbond_matrix[:, i]) for i in range(self.n_frames)]
        print(f"  平均每帧氢键数: {np.mean(hbonds_per_frame):.2f} ± {np.std(hbonds_per_frame):.2f}")
        print(f"  最小/最大氢键数: {np.min(hbonds_per_frame)} / {np.max(hbonds_per_frame)}")
    
    def calculate_intermittent_correlation(self, max_lag=None, tau_star=None):
        """
        计算间断氢键时间相关函数
        """
        if self.hbond_matrix is None:
            raise ValueError("请先运行氢键分析")
        
        if max_lag is None:
            max_lag = self.n_frames // 2
        
        if tau_star is not None:
            self.tau_star = tau_star
        print(f"woaini:{self.tau_star}")
        print(f"\n计算间断氢键时间相关函数...")
        print(f"  容忍时间 τ* = {self.tau_star} ps")
        print(f"  最大延迟 = {max_lag} 帧 ({max_lag * self.dt * self.stride} ps)")
        
        n_pairs, n_frames = self.hbond_matrix.shape
        
        # 转换容忍时间为帧数
        tau_star_frames = int(np.ceil(self.tau_star / (self.dt * self.stride)))
        
        # 计算间断相关函数
        C_tau = np.zeros(max_lag)
        norm_factor = 0
        
        print("  计算相关函数...")
        # 对每个初始时间求平均
        for t0 in tqdm(range(n_frames - max_lag), desc="计算C(τ)"):
            # 获取t0时刻存在的氢键
            hbonds_at_t0 = np.where(self.hbond_matrix[:, t0])[0]
            
            if len(hbonds_at_t0) == 0:
                continue
            
            norm_factor += len(hbonds_at_t0)
            
            # 对每个延迟时间τ
            for tau in range(max_lag):
                t = t0 + tau
                count = 0
                
                # 检查每个在t0时刻存在的氢键在t时刻是否"存在"（间断定义）
                for hbond_idx in hbonds_at_t0:
                    # 检查从t0到t的窗口
                    window = self.hbond_matrix[hbond_idx, t0:t+1]
                    
                    # 间断定义：允许断裂，但断裂间隔不超过tau_star
                    if self._is_intermittent_present(window, tau_star_frames):
                        count += 1
                
                C_tau[tau] += count
        
        # 归一化
        if norm_factor > 0:
            C_tau = C_tau / norm_factor
        
        # 时间轴
        times = np.arange(max_lag) * self.dt * self.stride
        
        self.correlation_function = (times, C_tau)
        
        print("  时间相关函数计算完成!")
        return times, C_tau
    
    def _is_intermittent_present(self, window, tau_star_frames):
        """
        判断在间断定义下氢键是否存在
        """
        # 如果最后一个时刻存在，则直接返回True
        if window[-1]:
            return True
        
        # 检查最后tau_star_frames帧内是否有存在
        if len(window) <= tau_star_frames:
            return np.any(window)
        else:
            return np.any(window[-tau_star_frames:])
    
    def fit_correlation_function(self, n_components=2, fit_range=None):
        """
        用多指数函数拟合相关函数
        """
        if self.correlation_function is None:
            raise ValueError("请先计算相关函数")
        
        times, C_tau = self.correlation_function
        
        # 确定拟合范围
        if fit_range is None:
            fit_start = 0
            # 拟合到C(t)下降到0.05或最后一个点
            idx = np.where(C_tau > 0.05)[0]
            if len(idx) > 0:
                fit_end = min(times[idx[-1]] * 1.2, times[-1])
            else:
                fit_end = times[-1]
        else:
            fit_start, fit_end = fit_range
        
        # 选择拟合数据点
        mask = (times >= fit_start) & (times <= fit_end)
        fit_times = times[mask]
        fit_C = C_tau[mask]
        
        if len(fit_times) < n_components * 2:
            raise ValueError(f"拟合数据点太少 ({len(fit_times)})，减少组分数或增加拟合范围")
        
        print(f"\n拟合时间相关函数...")
        print(f"  拟合范围: {fit_start:.1f} - {fit_end:.1f} ps")
        print(f"  指数衰减组分数: {n_components}")
        
        # 定义多指数衰减函数
        def multi_exp(t, *params):
            result = np.zeros_like(t)
            for i in range(n_components):
                A = params[2*i]
                tau = params[2*i + 1]
                result += A * np.exp(-t / tau)
            if len(params) > 2*n_components:
                result += params[-1]  # offset
            return result
        
        # 初始猜测值
        p0 = []
        for i in range(n_components):
            A0 = 1.0 / n_components
            tau0 = 10**(i) * self.dt
            p0.extend([A0, tau0])
        
        # 如果需要，添加offset
        offset = 0.0
        if np.min(fit_C) > 0.01:
            offset = np.min(fit_C) * 0.5
            p0.append(offset)
        
        # 拟合
        try:
            popt, pcov = curve_fit(multi_exp, fit_times, fit_C, p0=p0, 
                                  maxfev=5000, bounds=(0, np.inf))
            
            # 提取拟合参数
            self.lifetime_components = []
            for i in range(n_components):
                A = popt[2*i]
                tau = popt[2*i + 1]
                self.lifetime_components.append((A, tau))
                print(f"  组分 {i+1}: A={A:.3f}, τ={tau:.3f} ps")
            
            # 计算平均寿命 (加权平均)
            weights = [comp[0] for comp in self.lifetime_components]
            taus = [comp[1] for comp in self.lifetime_components]
            self.average_lifetime = np.sum(np.array(weights) * np.array(taus))
            
            # 计算积分平均寿命
            integral_lifetime = simpson(C_tau, times)
            
            print(f"\n寿命结果:")
            print(f"  加权平均寿命: {self.average_lifetime:.3f} ps")
            print(f"  积分平均寿命: {integral_lifetime:.3f} ps")
            
            return {
                'times': times,
                'C_tau': C_tau,
                'fit_times': fit_times,
                'fit_C': multi_exp(fit_times, *popt),
                'amplitudes': weights,
                'time_constants': taus,
                'weighted_lifetime': self.average_lifetime,
                'integral_lifetime': integral_lifetime
            }
            
        except Exception as e:
            print(f"拟合失败: {e}")
            return None
    
    def analyze_residence_time(self):
        """
        分析水分子的停留时间（在选区内的持续时间）
        """
        if not self.dynamic_selection:
            raise ValueError("需要动态选区信息")
        
        print(f"\n分析水分子停留时间...")
        
        # 存储每个氧原子在选区内的帧
        oxygen_in_region = {}
        
        # 遍历所有帧
        for frame_idx in tqdm(self.frame_indices, desc="分析停留时间"):
            # 获取当前帧在选区内的氧原子
            oxygens = self._get_dynamic_selection_at_frame(frame_idx, self.donor_selection)
            
            for ox in oxygens:
                idx = ox.index
                if idx not in oxygen_in_region:
                    oxygen_in_region[idx] = []
                oxygen_in_region[idx].append(frame_idx)
        
        # 计算每个氧原子的停留时间（连续在选区内的持续时间）
        residence_times = []
        
        for idx, frames in oxygen_in_region.items():
            if len(frames) < 2:
                continue
            
            # 排序
            frames_sorted = sorted(frames)
            
            # 找出连续区间
            intervals = []
            start = frames_sorted[0]
            current = start
            
            for f in frames_sorted[1:]:
                if f == current + self.stride:  # 连续帧
                    current = f
                else:
                    # 区间结束
                    duration = (current - start) * self.dt * self.stride + self.dt
                    intervals.append(duration)
                    start = f
                    current = f
            
            # 最后一个区间
            duration = (current - start) * self.dt * self.stride + self.dt
            intervals.append(duration)
            
            residence_times.extend(intervals)
        
        if residence_times:
            residence_times = np.array(residence_times)
            print(f"  分析 {len(oxygen_in_region)} 个水分子")
            print(f"  停留事件数: {len(residence_times)}")
            print(f"  平均停留时间: {np.mean(residence_times):.2f} ± {np.std(residence_times):.2f} ps")
            print(f"  中位停留时间: {np.median(residence_times):.2f} ps")
            print(f"  最大停留时间: {np.max(residence_times):.2f} ps")
            
            return residence_times
        else:
            print("  未找到停留事件")
            return None
    
    def plot_results(self, output_prefix="water_hbond_lifetime"):
        """
        绘制结果图形
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 1. 时间相关函数
        if self.correlation_function is not None:
            times, C_tau = self.correlation_function
            ax = axes[0, 0]
            ax.plot(times, C_tau, 'b-', linewidth=2, label='C(τ)')
            
            # 添加指数拟合（如果有）
            if self.lifetime_components is not None:
                fit_curve = np.zeros_like(times)
                for i, (A, tau) in enumerate(self.lifetime_components):
                    component = A * np.exp(-times / tau)
                    ax.plot(times, component, '--', linewidth=1.5, 
                            alpha=0.7, label=f'组分 {i+1}: τ={tau:.2f} ps')
                    fit_curve += component
                ax.plot(times, fit_curve, 'r--', linewidth=2.5, label='总拟合')
                
                # 添加文本
                textstr = f'平均寿命: {self.average_lifetime:.2f} ps\n'
                textstr += f'容忍时间 τ*: {self.tau_star} ps\n'
                textstr += f'选区: {self.donor_selection[:50]}...'
                
                props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
                ax.text(0.05, 0.95, textstr, transform=ax.transAxes, 
                       fontsize=9, verticalalignment='top', bbox=props)
            
            ax.set_xlabel('时间 τ (ps)')
            ax.set_ylabel('时间相关函数 C(τ)')
            ax.set_title('水分子氢键寿命时间相关函数')
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=9)
        
        # 2. 氢键数量时间序列
        if self.hbond_matrix is not None:
            ax = axes[0, 1]
            n_hbonds_per_frame = [np.sum(self.hbond_matrix[:, i]) for i in range(self.n_frames)]
            time_axis = np.arange(self.n_frames) * self.dt * self.stride
            
            ax.plot(time_axis, n_hbonds_per_frame, 'b-', alpha=0.7, linewidth=1.5)
            ax.set_xlabel('时间 (ps)')
            ax.set_ylabel('氢键数量')
            ax.set_title(f'选区水分子氢键数量\n平均: {np.mean(n_hbonds_per_frame):.1f} ± {np.std(n_hbonds_per_frame):.1f}')
            ax.grid(True, alpha=0.3)
            
            # 添加移动平均
            if len(n_hbonds_per_frame) > 10:
                window = max(1, len(n_hbonds_per_frame) // 50)
                moving_avg = np.convolve(n_hbonds_per_frame, np.ones(window)/window, mode='valid')
                ax.plot(time_axis[window-1:], moving_avg, 'r-', linewidth=2, 
                       label=f'移动平均 (窗口={window})')
                ax.legend()
        
        # 3. 停留时间分布
        try:
            residence_times = self.analyze_residence_time()
            if residence_times is not None:
                ax = axes[1, 0]
                # 对数坐标
                ax.hist(residence_times, bins=50, alpha=0.7, color='green', 
                       edgecolor='black', log=True)
                ax.set_xlabel('停留时间 (ps)')
                ax.set_ylabel('频率 (log)')
                ax.set_title(f'水分子在选区内停留时间分布\nN={len(residence_times)} 事件')
                ax.grid(True, alpha=0.3)
                
                # 添加统计信息
                stats_text = f'平均: {np.mean(residence_times):.1f} ps\n'
                stats_text += f'中位: {np.median(residence_times):.1f} ps\n'
                stats_text += f'最长: {np.max(residence_times):.1f} ps'
                ax.text(0.95, 0.95, stats_text, transform=ax.transAxes,
                       fontsize=9, verticalalignment='top', horizontalalignment='right',
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        except:
            axes[1, 0].text(0.5, 0.5, '停留时间分析失败', 
                           ha='center', va='center', transform=axes[1, 0].transAxes)
        
        # 4. 氢键对持久性热图
        if self.hbond_matrix is not None and self.hbond_pairs is not None:
            ax = axes[1, 1]
            
            # 选择一些示例氢键对显示（最多50个）
            n_to_show = min(50, len(self.hbond_pairs))
            indices = np.random.choice(len(self.hbond_pairs), n_to_show, replace=False)
            
            # 创建热图数据
            heatmap_data = self.hbond_matrix[indices, :]
            
            # 按持久性排序
            persistence = np.sum(heatmap_data, axis=1)
            sort_idx = np.argsort(persistence)[::-1]
            heatmap_data = heatmap_data[sort_idx]
            
            im = ax.imshow(heatmap_data, aspect='auto', cmap='RdYlBu', 
                          interpolation='nearest')
            ax.set_xlabel('帧索引')
            ax.set_ylabel('氢键对 (示例)')
            ax.set_title(f'氢键存在热图 (示例 {n_to_show} 对)')
            
            # 添加颜色条
            plt.colorbar(im, ax=ax, label='氢键存在')
        
        plt.tight_layout()
        plt.savefig(f'{output_prefix}_results.png', dpi=300, bbox_inches='tight')
        print(f"\n图形已保存: {output_prefix}_results.png")
        plt.show()
    
    def save_results(self, output_prefix="water_hbond_lifetime"):
        """
        保存分析结果
        """
        print(f"\n保存结果...")
        
        # 保存参数
        with open(f'{output_prefix}_params.txt', 'w') as f:
            f.write("动态选区水分子氢键寿命分析参数\n")
            f.write("="*60 + "\n")
            f.write(f"拓扑文件: {self.u.filename}\n")
            f.write(f"轨迹文件: {self.u.trajectory.filename}\n")
            f.write(f"分析帧范围: {self.start_frame}-{self.end_frame} (步长 {self.stride})\n")
            f.write(f"分析帧数: {self.n_frames}\n")
            f.write(f"总时间: {self.total_time:.1f} ps\n")
            f.write(f"时间间隔: {self.dt} ps/frame\n")
            f.write(f"PBC处理: {self.pbc}\n")
            f.write(f"氢键标准:\n")
            f.write(f"  H-A距离: ≤ {self.d_h_cutoff} Å\n")
            f.write(f"  D-H-A角度: ≥ {self.angle_cutoff} °\n")
            f.write(f"  容忍时间 τ*: {self.tau_star} ps\n")
            f.write(f"动态选区:\n")
            f.write(f"  给体: {self.donor_selection}\n")
            f.write(f"  受体: {self.acceptor_selection}\n")
        
        # 保存时间相关函数
        if self.correlation_function is not None:
            times, C_tau = self.correlation_function
            np.savetxt(f'{output_prefix}_correlation.dat', 
                      np.column_stack([times, C_tau]),
                      header='时间(ps)  时间相关函数C(tau)',
                      fmt='%.6f')
        
        # 保存氢键矩阵（稀疏格式）
        if self.hbond_matrix is not None and self.hbond_pairs is not None:
            # 保存为CSV格式
            import csv
            
            with open(f'{output_prefix}_hbond_matrix.csv', 'w', newline='') as f:
                writer = csv.writer(f)
                # 写入表头
                header = ['Frame'] + [f'Pair_{i}' for i in range(len(self.hbond_pairs))]
                writer.writerow(header)
                
                # 写入数据
                for frame_idx in range(self.n_frames):
                    row = [frame_idx] + list(self.hbond_matrix[:, frame_idx].astype(int))
                    writer.writerow(row)
            
            # 保存氢键对信息
            with open(f'{output_prefix}_hbond_pairs.txt', 'w') as f:
                f.write("氢键对列表 (给体氧索引, 受体氧索引)\n")
                f.write("="*60 + "\n")
                for i, (d_idx, a_idx) in enumerate(self.hbond_pairs):
                    f.write(f"Pair_{i}: ({d_idx}, {a_idx})\n")
        
        # 保存拟合结果
        if self.lifetime_components is not None:
            with open(f'{output_prefix}_lifetimes.txt', 'w') as f:
                f.write("氢键寿命拟合结果\n")
                f.write("="*60 + "\n")
                f.write(f"加权平均寿命: {self.average_lifetime:.4f} ps\n")
                
                if self.correlation_function is not None:
                    times, C_tau = self.correlation_function
                    integral = simpson(C_tau, times)
                    f.write(f"积分平均寿命: {integral:.4f} ps\n")
                
                f.write("\n指数衰减组分:\n")
                f.write("组分  振幅(A)  时间常数(τ, ps)  贡献比例(%)\n")
                
                total_A = sum(comp[0] for comp in self.lifetime_components)
                for i, (A, tau) in enumerate(self.lifetime_components):
                    percentage = (A / total_A * 100) if total_A > 0 else 0
                    f.write(f"{i+1:3d}   {A:.4f}     {tau:.4f}         {percentage:.2f}\n")
        
        print(f"结果已保存到 {output_prefix}_* 文件")


def main():
    """
    主函数：示例如何使用动态选区分析
    """
    parser = argparse.ArgumentParser(description='动态选区水分子氢键寿命分析')
    parser.add_argument('-s', '--topology', default='prod.tpr', help='拓扑文件 (.gro, .pdb, .tpr)')
    parser.add_argument('-f', '--trajectory', default='prod.xtc', help='轨迹文件 (.xtc, .trr)')
    parser.add_argument('-o', '--output', default='water_hbond', help='输出文件前缀')
    parser.add_argument('--dt', type=float, default=20.0, help='时间间隔 (ps/frame)')
    parser.add_argument('--start', type=int, default=49500, help='起始帧索引')
    parser.add_argument('--end', type=int, default=50000, help='结束帧索引')
    parser.add_argument('--stride', type=int, default=1, help='帧间隔')
    parser.add_argument('--tau-star', type=float, default=20.0, help='容忍时间 τ* (ps)')
    parser.add_argument('--d-h-cutoff', type=float, default=2.5, help='H-A最大距离 (Å)')
    parser.add_argument('--angle-cutoff', type=float, default=150.0, help='D-H-A最小角度 (°)')
    parser.add_argument('--no-pbc', action='store_true', help='禁用PBC')
    
    # 动态选区示例
    parser.add_argument('--selection', type=str, 
                       default='byres name OW and prop z >= 14 and prop z <= 20',
                       help='动态选择字符串 (MDAnalysis语法)')
    
    args = parser.parse_args()
    
    # 创建分析器
    analyzer = DynamicWaterHBondLifetime(
        topology=args.topology,
        trajectory=args.trajectory,
        dt=args.dt,
        start_frame=args.start,
        end_frame=args.end,
        stride=args.stride,
        pbc=not args.no_pbc
    )
    
    # 设置氢键标准
    analyzer.set_hbond_criteria(
        d_h_cutoff=args.d_h_cutoff,
        angle_cutoff=args.angle_cutoff,
        tau_star=args.tau_star
    )
    
    # 设置动态选区
    analyzer.set_dynamic_selections(
        donor_selection=args.selection,
        acceptor_selection=args.selection  # 水-水氢键，给体和受体相同
    )
    
    # 运行氢键分析
    analyzer.run_hbond_analysis()
    
    # 计算时间相关函数
    analyzer.calculate_intermittent_correlation(max_lag=min(200, analyzer.n_frames // 2))
    
    # 拟合
    analyzer.fit_correlation_function(n_components=2)
    
    # 保存结果
    analyzer.save_results(output_prefix=args.output)
    
    # 绘制图形
    analyzer.plot_results(output_prefix=args.output)
    
    print("\n分析完成!")


if __name__ == "__main__":
    main()