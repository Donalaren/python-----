#!/usr/bin/env python3
"""
Dynamic Water Hydrogen Bond Lifetime Analysis
For GROMACS trajectories with dynamic selections
Author: AI Assistant
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.integrate import simpson
import warnings
warnings.filterwarnings('ignore')
import argparse
import csv

import MDAnalysis as mda
from MDAnalysis.lib.distances import capped_distance
from tqdm import tqdm

class DynamicWaterHBondLifetime:
    """
    Dynamic water hydrogen bond lifetime analysis class
    Supports MDAnalysis selection syntax with dynamic updates
    """
    
    def __init__(self, topology, trajectory, dt=1.0, 
                 start_frame=None, end_frame=None, stride=1,
                 pbc=True, box=None):
        """
        Initialize analyzer
        
        Parameters:
        ----------
        topology : str
            Topology file path (.gro, .pdb, .tpr)
        trajectory : str
            Trajectory file path (.xtc, .trr)
        dt : float
            Time interval between frames (ps/frame)
        start_frame : int, optional
            Starting frame index (0-based)
        end_frame : int, optional
            Ending frame index (inclusive)
        stride : int
            Frame stride for analysis
        pbc : bool
            Enable periodic boundary conditions
        box : array_like, optional
            Custom box dimensions [a, b, c, alpha, beta, gamma]
        """
        print(f"Loading trajectory: {topology}, {trajectory}")
        self.u = mda.Universe(topology, trajectory)
        
        # Frame settings
        self.total_frames = len(self.u.trajectory)
        self.start_frame = start_frame if start_frame is not None else 0
        self.end_frame = end_frame if end_frame is not None else self.total_frames - 1
        self.stride = stride
        
        # Actual frames to analyze
        self.frame_indices = list(range(self.start_frame, 
                                        min(self.end_frame + 1, self.total_frames), 
                                        self.stride))
        self.n_frames = len(self.frame_indices)
        
        # Time parameters
        self.dt = dt
        self.total_time = (self.n_frames - 1) * dt * stride
        
        # PBC settings
        self.pbc = pbc
        self.custom_box = box
        
        # Hydrogen bond criteria (default)
        self.d_h_cutoff = 2.5  # Å, H-A distance
        self.angle_cutoff = 150.0  # degrees, D-H-A angle
        self.tau_star = 2.0  # ps, tolerance time
        
        # Selection parameters
        self.donor_selection = None
        self.acceptor_selection = None
        self.dynamic_selection = False
        
        # Storage
        self.hbond_matrix = None
        self.hbond_pairs = None
        self.correlation_function = None
        self.lifetime_components = None
        self.average_lifetime = None
        
        print(f"Trajectory information:")
        print(f"  Total frames: {self.total_frames}")
        print(f"  Analysis range: frames {self.start_frame} to {self.end_frame} (stride {self.stride})")
        print(f"  Frames analyzed: {self.n_frames}")
        print(f"  Total analysis time: {self.total_time:.1f} ps")
        print(f"  PBC: {'Enabled' if pbc else 'Disabled'}")
    
    def set_hbond_criteria(self, d_h_cutoff=2.5, angle_cutoff=150.0, tau_star=2.0):
        """
        Set hydrogen bond criteria
        """
        self.d_h_cutoff = d_h_cutoff
        self.angle_cutoff = angle_cutoff
        self.tau_star = tau_star
        print(f"Hydrogen bond criteria:")
        print(f"  H-A distance ≤ {d_h_cutoff} Å")
        print(f"  D-H-A angle ≥ {angle_cutoff}°")
        print(f"  Tolerance time τ* = {tau_star} ps")
    
    def set_dynamic_selections(self, donor_selection, acceptor_selection=None):
        """
        Set dynamic selections
        
        Parameters:
        ----------
        donor_selection : str
            Donor selection string (MDAnalysis syntax)
            Example: "resname SOL and name O and around 3.5 protein"
        acceptor_selection : str, optional
            Acceptor selection string, same as donor if None
        """
        self.donor_selection = donor_selection
        self.acceptor_selection = acceptor_selection if acceptor_selection else donor_selection
        self.dynamic_selection = True
        
        print(f"Dynamic selections:")
        print(f"  Donors: {donor_selection}")
        print(f"  Acceptors: {acceptor_selection if acceptor_selection else 'Same as donors'}")
        
        # Test selection
        try:
            test_ag = self.u.select_atoms(donor_selection)
            print(f"  Initial frame donor atoms: {len(test_ag)}")
        except Exception as e:
            print(f"  Selection syntax error: {e}")
    
    def _get_dynamic_selection_at_frame(self, frame_idx, selection_string):
        """
        Execute dynamic selection at specific frame
        
        Returns:
        ----------
        atom_group : MDAnalysis.AtomGroup
            Selected atom group
        """
        self.u.trajectory[frame_idx]
        return self.u.select_atoms(selection_string)
    
    def _find_water_hydrogens(self, oxygen_atoms):
        """
        Find hydrogen atoms bonded to oxygen atoms
        Assumes each water oxygen has 2 hydrogens
        """
        hydrogens = []
        donor_atoms = []  # Oxygen atoms (donors)
        
        for ox in oxygen_atoms:
            bonded_h = []
            for bond in ox.bonds:
                for atom in bond:
                    if atom != ox and atom.element == 'H':
                        bonded_h.append(atom)
            
            if len(bonded_h) >= 2:
                h1, h2 = bonded_h[:2]
                hydrogens.extend([h1, h2])
                donor_atoms.extend([ox, ox])
            elif len(bonded_h) == 1:
                hydrogens.append(bonded_h[0])
                donor_atoms.append(ox)
        
        return hydrogens, donor_atoms
    
    def _calculate_hbonds_frame(self, frame_idx):
        """
        Calculate hydrogen bonds for single frame
        
        Returns:
        ----------
        hbond_list : list of tuples
            List of hydrogen bonds as (donor_oxygen_idx, acceptor_oxygen_idx)
        """
        # Get box for PBC
        if self.pbc:
            box = self.custom_box if self.custom_box else self.u.dimensions
        else:
            box = None
        
        # Dynamic selection
        donor_oxygens = self._get_dynamic_selection_at_frame(frame_idx, self.donor_selection)
        acceptor_oxygens = self._get_dynamic_selection_at_frame(frame_idx, self.acceptor_selection)
        
        if len(donor_oxygens) == 0 or len(acceptor_oxygens) == 0:
            return []
        
        # Find hydrogens for donor oxygens
        donor_hydrogens, donor_oxygen_atoms = self._find_water_hydrogens(donor_oxygens)
        
        if len(donor_hydrogens) == 0:
            return []
        
        # Get coordinates
        acceptor_pos = acceptor_oxygens.positions
        donor_h_pos = np.array([h.position for h in donor_hydrogens])
        donor_o_pos = np.array([o.position for o in donor_oxygen_atoms])
        
        # Calculate H-A distances
        pairs, distances = capped_distance(donor_h_pos, acceptor_pos,
                                          max_cutoff=self.d_h_cutoff,
                                          box=box)
        
        if len(pairs) == 0:
            return []
        
        hbond_list = []
        
        # Check D-H-A angle for each potential H-A pair
        for (h_idx, a_idx), d_ha in zip(pairs, distances):
            if d_ha > self.d_h_cutoff:
                continue
            
            # Get corresponding oxygen index
            donor_o_idx = h_idx // 2  # Assuming 2 hydrogens per oxygen
            
            # Calculate D-H-A angle
            d_pos = donor_o_pos[donor_o_idx]
            h_pos = donor_h_pos[h_idx]
            a_pos = acceptor_pos[a_idx]
            
            dh = h_pos - d_pos
            ha = a_pos - h_pos
            
            dh_norm = np.linalg.norm(dh)
            ha_norm = np.linalg.norm(ha)
            
            if dh_norm == 0 or ha_norm == 0:
                continue
            
            cos_angle = np.dot(dh, ha) / (dh_norm * ha_norm)
            cos_angle = np.clip(cos_angle, -1.0, 1.0)
            angle = np.degrees(np.arccos(cos_angle))
            
            if angle >= self.angle_cutoff:
                donor_oxygen_atom = donor_oxygen_atoms[donor_o_idx]
                acceptor_oxygen_atom = acceptor_oxygens[a_idx]
                
                # Avoid self-hydrogen bonds
                if donor_oxygen_atom.index != acceptor_oxygen_atom.index:
                    hbond_list.append((donor_oxygen_atom.index, acceptor_oxygen_atom.index))
        
        return list(set(hbond_list))
    
    def run_hbond_analysis(self):
        """
        Run hydrogen bond analysis across all frames
        """
        if not self.dynamic_selection:
            raise ValueError("Please set dynamic selections first")
        
        print(f"\nStarting hydrogen bond analysis...")
        print(f"  Analyzing {self.n_frames} frames")
        
        all_hbonds = []
        
        for i, frame_idx in enumerate(tqdm(self.frame_indices, desc="Analyzing H-bonds")):
            hbonds = self._calculate_hbonds_frame(frame_idx)
            all_hbonds.append(hbonds)
            
            if i == 0:
                print(f"  Frame 0 hydrogen bonds: {len(hbonds)}")
        
        print(f"Hydrogen bond analysis complete!")
        
        # Build hydrogen bond matrix
        self._build_hbond_matrix(all_hbonds)
    
    def _build_hbond_matrix(self, all_hbonds):
        """
        Build hydrogen bond existence matrix
        """
        print("\nBuilding hydrogen bond matrix...")
        
        # Collect all unique hydrogen bond pairs
        all_pairs = set()
        for hbonds in all_hbonds:
            for pair in hbonds:
                all_pairs.add(pair)
        
        self.hbond_pairs = list(all_pairs)
        n_pairs = len(self.hbond_pairs)
        
        print(f"  Unique hydrogen bond pairs: {n_pairs}")
        
        # Create existence matrix
        self.hbond_matrix = np.zeros((n_pairs, self.n_frames), dtype=bool)
        
        # Dictionary for fast lookup
        pair_to_index = {pair: i for i, pair in enumerate(self.hbond_pairs)}
        
        # Fill matrix
        for frame_idx, hbonds in enumerate(all_hbonds):
            for pair in hbonds:
                if pair in pair_to_index:
                    self.hbond_matrix[pair_to_index[pair], frame_idx] = True
        
        # Statistics
        hbonds_per_frame = [np.sum(self.hbond_matrix[:, i]) for i in range(self.n_frames)]
        print(f"  Average H-bonds per frame: {np.mean(hbonds_per_frame):.2f} ± {np.std(hbonds_per_frame):.2f}")
        print(f"  Min/Max H-bonds: {np.min(hbonds_per_frame)} / {np.max(hbonds_per_frame)}")
    
    def calculate_intermittent_correlation(self, max_lag=None, tau_star=None):
        """
        计算间断氢键时间相关函数
        修改：对于τ < τ*的情况，按照实际存在状态判断
        """
        if self.hbond_matrix is None:
            raise ValueError("请先运行氢键分析")
        
        if max_lag is None:
            max_lag = self.n_frames // 2
        
        if tau_star is not None:
            self.tau_star = tau_star
        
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
        
        # 预计算每个氢键的存在状态（考虑间断定义）
        # 这会占用更多内存，但计算更快
        intermittent_matrix = np.zeros((n_pairs, n_frames), dtype=bool)
        
        for pair_idx in tqdm(range(n_pairs), desc="预处理氢键状态"):
            sequence = self.hbond_matrix[pair_idx, :]
            intermittent_sequence = np.zeros(n_frames, dtype=bool)
            
            # 对于每个时间点，判断氢键是否存在（间断定义）
            for t in range(n_frames):
                # 检查当前时刻是否存在
                if sequence[t]:
                    intermittent_sequence[t] = True
                else:
                    # 检查过去tau_star_frames帧内是否存在
                    start = max(0, t - tau_star_frames + 1)
                    if np.any(sequence[start:t+1]):
                        intermittent_sequence[t] = True
                    else:
                        intermittent_sequence[t] = False
            
            intermittent_matrix[pair_idx, :] = intermittent_sequence
        
        # 使用预处理的存在矩阵计算相关函数
        for t0 in tqdm(range(n_frames - max_lag), desc="计算C(τ)"):
            # 获取t0时刻存在的氢键（间断定义）
            hbonds_at_t0 = np.where(intermittent_matrix[:, t0])[0]
            
            if len(hbonds_at_t0) == 0:
                continue
            
            norm_factor += len(hbonds_at_t0)
            
            # 对每个延迟时间τ
            for tau in range(max_lag):
                t = t0 + tau
                count = 0
                
                # 检查每个在t0时刻存在的氢键在t时刻是否存在（间断定义）
                for hbond_idx in hbonds_at_t0:
                    if intermittent_matrix[hbond_idx, t]:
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
    
    def fit_correlation_function(self, n_components=2, fit_range=None):
        """
        Fit correlation function with multi-exponential function
        """
        if self.correlation_function is None:
            raise ValueError("Please calculate correlation function first")
        
        times, C_tau = self.correlation_function
        
        # Determine fit range
        if fit_range is None:
            fit_start = 0
            idx = np.where(C_tau > 0.05)[0]
            if len(idx) > 0:
                fit_end = min(times[idx[-1]] * 1.2, times[-1])
            else:
                fit_end = times[-1]
        else:
            fit_start, fit_end = fit_range
        
        # Select data for fitting
        mask = (times >= fit_start) & (times <= fit_end)
        fit_times = times[mask]
        fit_C = C_tau[mask]
        
        if len(fit_times) < n_components * 2:
            raise ValueError(f"Too few data points ({len(fit_times)}), reduce components or increase fit range")
        
        print(f"\nFitting correlation function...")
        print(f"  Fit range: {fit_start:.1f} - {fit_end:.1f} ps")
        print(f"  Exponential components: {n_components}")
        
        # Multi-exponential function
        def multi_exp(t, *params):
            result = np.zeros_like(t)
            for i in range(n_components):
                A = params[2*i]
                tau = params[2*i + 1]
                result += A * np.exp(-t / tau)
            if len(params) > 2*n_components:
                result += params[-1]
            return result
        
        # Initial guesses
        p0 = []
        for i in range(n_components):
            A0 = 1.0 / n_components
            tau0 = 10**(i) * self.dt
            p0.extend([A0, tau0])
        
        offset = 0.0
        if np.min(fit_C) > 0.01:
            offset = np.min(fit_C) * 0.5
            p0.append(offset)
        
        # Fit
        try:
            popt, pcov = curve_fit(multi_exp, fit_times, fit_C, p0=p0, 
                                  maxfev=5000, bounds=(0, np.inf))
            
            # Extract fit parameters
            self.lifetime_components = []
            for i in range(n_components):
                A = popt[2*i]
                tau = popt[2*i + 1]
                self.lifetime_components.append((A, tau))
                print(f"  Component {i+1}: A={A:.3f}, τ={tau:.3f} ps")
            
            # Calculate average lifetime
            weights = [comp[0] for comp in self.lifetime_components]
            taus = [comp[1] for comp in self.lifetime_components]
            self.average_lifetime = np.sum(np.array(weights) * np.array(taus))
            
            # Calculate integral lifetime
            integral_lifetime = simpson(C_tau, times)
            
            print(f"\nLifetime results:")
            print(f"  Weighted average lifetime: {self.average_lifetime:.3f} ps")
            print(f"  Integral average lifetime: {integral_lifetime:.3f} ps")
            
            return {
                'times': times,
                'C_tau': C_tau,
                'fit_times': fit_times,
                'fit_C': multi_exp(fit_times, *popt),
                'amplitudes': weights,
                'time_constants': taus,
                'weighted_lifetime': self.average_lifetime,
                'integral_lifetime': integral_lifetime,
                'fit_params': popt
            }
            
        except Exception as e:
            print(f"  Fit failed: {e}")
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
                    # 区间结束，计算停留时间
                    frame_count = (current - start) // self.stride + 1
                    duration = frame_count * self.dt * self.stride
                    intervals.append(duration)
                    start = f
                    current = f

            # 最后一个区间
            frame_count = (current - start) // self.stride + 1
            duration = frame_count * self.dt * self.stride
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
    
    def _save_parameters(self, output_prefix):
        """
        Save analysis parameters to file
        """
        print(f"\nSaving parameters...")
        
        with open(f'{output_prefix}_parameters.txt', 'w') as f:
            f.write("Dynamic Water Hydrogen Bond Lifetime Analysis Parameters\n")
            f.write("="*60 + "\n")
            f.write(f"Topology file: {self.u.filename}\n")
            f.write(f"Trajectory file: {self.u.trajectory.filename}\n")
            f.write(f"Frame range: {self.start_frame}-{self.end_frame} (stride {self.stride})\n")
            f.write(f"Frames analyzed: {self.n_frames}\n")
            f.write(f"Total time: {self.total_time:.1f} ps\n")
            f.write(f"Time interval: {self.dt} ps/frame\n")
            f.write(f"PBC: {self.pbc}\n")
            f.write(f"Hydrogen bond criteria:\n")
            f.write(f"  H-A distance: ≤ {self.d_h_cutoff} Å\n")
            f.write(f"  D-H-A angle: ≥ {self.angle_cutoff} °\n")
            f.write(f"  Tolerance time τ*: {self.tau_star} ps\n")
            f.write(f"Dynamic selections:\n")
            f.write(f"  Donors: {self.donor_selection}\n")
            f.write(f"  Acceptors: {self.acceptor_selection}\n")
            
            if self.hbond_matrix is not None:
                hbonds_per_frame = [np.sum(self.hbond_matrix[:, i]) for i in range(self.n_frames)]
                f.write(f"\nHydrogen bond statistics:\n")
                f.write(f"  Unique H-bond pairs: {len(self.hbond_pairs)}\n")
                f.write(f"  Average H-bonds/frame: {np.mean(hbonds_per_frame):.2f}\n")
                f.write(f"  Std H-bonds/frame: {np.std(hbonds_per_frame):.2f}\n")
            
            if self.average_lifetime is not None:
                f.write(f"\nLifetime results:\n")
                f.write(f"  Weighted average lifetime: {self.average_lifetime:.4f} ps\n")
                if self.correlation_function is not None:
                    times, C_tau = self.correlation_function
                    integral = simpson(C_tau, times)
                    f.write(f"  Integral average lifetime: {integral:.4f} ps\n")
        
        print(f"  Parameters saved to {output_prefix}_parameters.txt")
    
    def plot_results(self, output_prefix="water_hbond"):
        """
        Plot analysis results and save raw data to files
        All plots in English, save raw data to separate files
        """
        print(f"\nGenerating plots and saving raw data...")
        
        # First save parameters
        self._save_parameters(output_prefix)
        
        # Create figure
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 1. Time correlation function
        if self.correlation_function is not None:
            times, C_tau = self.correlation_function
            ax = axes[0, 0]
            ax.plot(times, C_tau, 'b-', linewidth=2, label='C(τ)')
            
            # Initialize variables for fit data
            fit_total = None
            fit_components = []
            
            # Save correlation function data with fit results if available
            with open(f'{output_prefix}_correlation_data.txt', 'w') as f:
                # Header with fit results if available
                f.write("# Time correlation function C(τ)\n")
                f.write("# Time(ps)  Correlation")
                
                if self.lifetime_components is not None:
                    # Calculate fit curves
                    fit_total = np.zeros_like(times)
                    fit_components = []
                    
                    f.write("  Fit_Total")
                    for i in range(len(self.lifetime_components)):
                        f.write(f"  Fit_Component_{i+1}")
                        fit_components.append(np.zeros_like(times))
                    
                    # Calculate each component and total fit
                    for i, (A, tau) in enumerate(self.lifetime_components):
                        component = A * np.exp(-times / tau)
                        fit_components[i] = component
                        fit_total += component
                    
                    f.write("\n")
                    f.write("# Fit results:\n")
                    f.write(f"# Weighted average lifetime: {self.average_lifetime:.6f} ps\n")
                    total_A = sum(comp[0] for comp in self.lifetime_components)
                    for i, (A, tau) in enumerate(self.lifetime_components):
                        percentage = (A / total_A * 100) if total_A > 0 else 0
                        f.write(f"# Component {i+1}: A={A:.6f}, τ={tau:.6f} ps, Contribution={percentage:.2f}%\n")
                else:
                    f.write("\n")
                    f.write("# No fit results available\n")
                
                f.write("# Data:\n")
                
                # Write data rows
                if self.lifetime_components is not None and fit_total is not None:
                    # Write data with fit results
                    for idx, t in enumerate(times):
                        row = f"{t:.6f}  {C_tau[idx]:.6f}  {fit_total[idx]:.6f}"
                        for comp in fit_components:
                            row += f"  {comp[idx]:.6f}"
                        f.write(row + "\n")
                else:
                    # Write data without fit results
                    for t, c in zip(times, C_tau):
                        f.write(f"{t:.6f}  {c:.6f}\n")
            
            print(f"  Correlation data saved to {output_prefix}_correlation_data.txt")
            
            # Add fit if available
            if self.lifetime_components is not None and fit_total is not None:
                # Plot each component
                for i, component in enumerate(fit_components):
                    ax.plot(times, component, '--', linewidth=1.5, 
                            alpha=0.7, label=f'Comp {i+1}: τ={self.lifetime_components[i][1]:.2f} ps')
                
                # Plot total fit
                ax.plot(times, fit_total, 'r--', linewidth=2.5, label='Total fit')
                
                textstr = f'Avg lifetime: {self.average_lifetime:.2f} ps\n'
                textstr += f'Tolerance τ*: {self.tau_star} ps'
                props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
                ax.text(0.05, 0.95, textstr, transform=ax.transAxes, 
                       fontsize=9, verticalalignment='top', bbox=props)
            
            ax.set_xlabel('Time τ (ps)', fontsize=11)
            ax.set_ylabel('Correlation function C(τ)', fontsize=11)
            ax.set_title('Hydrogen Bond Time Correlation Function', fontsize=12)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=9, loc='upper right')
            
            # 2. Hydrogen bond count time series
            if self.hbond_matrix is not None:
                ax = axes[0, 1]
                n_hbonds_per_frame = [np.sum(self.hbond_matrix[:, i]) for i in range(self.n_frames)]
                time_axis = np.arange(self.n_frames) * self.dt * self.stride
                
                ax.plot(time_axis, n_hbonds_per_frame, 'b-', alpha=0.7, linewidth=1.5)
                
                # Save hydrogen bond count data
                with open(f'{output_prefix}_hbond_count_data.txt', 'w') as f:
                    f.write("# Hydrogen bond count time series\n")
                    f.write("# Time(ps)  H-bond_count\n")
                    for t, count in zip(time_axis, n_hbonds_per_frame):
                        f.write(f"{t:.6f}  {count:d}\n")
                
                print(f"  H-bond count data saved to {output_prefix}_hbond_count_data.txt")
                
                ax.set_xlabel('Time (ps)', fontsize=11)
                ax.set_ylabel('Hydrogen bond count', fontsize=11)
                ax.set_title(f'Hydrogen Bond Count Time Series\nMean: {np.mean(n_hbonds_per_frame):.1f} ± {np.std(n_hbonds_per_frame):.1f}', 
                            fontsize=12)
                ax.grid(True, alpha=0.3)
                
                # Moving average
                if len(n_hbonds_per_frame) > 10:
                    window = max(1, len(n_hbonds_per_frame) // 50)
                    moving_avg = np.convolve(n_hbonds_per_frame, np.ones(window)/window, mode='valid')
                    ax.plot(time_axis[window-1:], moving_avg, 'r-', linewidth=2, 
                           label=f'Moving avg (window={window})')
                    ax.legend(fontsize=9)
            
            # 3. Residence time distribution
            try:
                residence_times = self.analyze_residence_time()
                if residence_times is not None:
                    ax = axes[1, 0]
                    
                    # Save residence time data
                    with open(f'{output_prefix}_residence_time_data.txt', 'w') as f:
                        f.write("# Water residence time distribution\n")
                        f.write("# Bin_center(ps)  Probability_density\n")
                        
                        # Create histogram
                        hist, bin_edges = np.histogram(residence_times, bins=50, density=True)
                        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
                        
                        for center, prob in zip(bin_centers, hist):
                            f.write(f"{center:.6f}  {prob:.6f}\n")
                    
                    print(f"  Residence time data saved to {output_prefix}_residence_time_data.txt")
                    
                    # Plot histogram
                    ax.hist(residence_times, bins=50, alpha=0.7, color='green', 
                           edgecolor='black', log=True)
                    ax.set_xlabel('Residence time (ps)', fontsize=11)
                    ax.set_ylabel('Frequency (log scale)', fontsize=11)
                    ax.set_title(f'Water Residence Time Distribution\nN={len(residence_times)} events', 
                               fontsize=12)
                    ax.grid(True, alpha=0.3)
                    
                    # Statistics text
                    stats_text = f'Mean: {np.mean(residence_times):.1f} ps\n'
                    stats_text += f'Median: {np.median(residence_times):.1f} ps\n'
                    stats_text += f'Max: {np.max(residence_times):.1f} ps'
                    ax.text(0.95, 0.95, stats_text, transform=ax.transAxes,
                           fontsize=9, verticalalignment='top', horizontalalignment='right',
                           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
            except Exception as e:
                print(f"  Residence time analysis failed: {e}")
                axes[1, 0].text(0.5, 0.5, 'Residence time analysis failed', 
                               ha='center', va='center', transform=axes[1, 0].transAxes,
                               fontsize=10)
            
            # 4. Hydrogen bond persistence heatmap
            if self.hbond_matrix is not None and self.hbond_pairs is not None:
                ax = axes[1, 1]
                
                # Select example hydrogen bonds: choose top 50 with longest total lifetime
                n_to_show = min(100, len(self.hbond_pairs))
                if n_to_show > 0:
                    # Calculate total lifetime (total frames present) for each hydrogen bond
                    persistence = np.sum(self.hbond_matrix, axis=1)
                    
                    # Get indices of top n_to_show hydrogen bonds with longest total lifetime
                    # argsort in descending order, get first n_to_show indices
                    top_indices = np.argsort(persistence)[::-1][:n_to_show]
                    
                    # Create heatmap data using top hydrogen bonds
                    heatmap_data = self.hbond_matrix[top_indices, :]
                    
                    # Sort by persistence (already sorted by top_indices)
                    # No need to sort again, as top_indices already gives descending order
                    
                    # Save heatmap data with lifetime information
                    with open(f'{output_prefix}_heatmap_data.txt', 'w') as f:
                        f.write("# Hydrogen bond persistence heatmap data (Top 50 by total lifetime)\n")
                        f.write("# Format: H-bond_pair_index Frame_index Presence(0/1)\n")
                        f.write("# Hydrogen bond pairs (donor_idx, acceptor_idx) with total lifetime (frames):\n")
                        
                        # Write information about each hydrogen bond pair
                        for i, idx in enumerate(top_indices):
                            d_idx, a_idx = self.hbond_pairs[idx]
                            total_frames = persistence[idx]
                            total_time = total_frames * self.dt * self.stride
                            f.write(f"# Pair_{i}: Donor={d_idx}, Acceptor={a_idx}, "
                                   f"Frames={total_frames}, Time={total_time:.2f} ps\n")
                        
                        f.write("# Data:\n")
                        
                        # Save as sparse format
                        for i, hbond_idx in enumerate(top_indices):
                            frames_present = np.where(self.hbond_matrix[hbond_idx, :])[0]
                            for frame_idx in frames_present:
                                f.write(f"{i}  {frame_idx}  1\n")
                    
                    print(f"  Heatmap data saved to {output_prefix}_heatmap_data.txt")
                    
                    # Plot heatmap
                    im = ax.imshow(heatmap_data, aspect='auto', cmap='RdYlBu', 
                                  interpolation='nearest')
                    ax.set_xlabel('Frame index', fontsize=11)
                    ax.set_ylabel('Hydrogen bond pair (Top 50 by lifetime)', fontsize=11)
                    ax.set_title(f'Hydrogen Bond Persistence Heatmap\n(Top {n_to_show} by total lifetime)', 
                               fontsize=12)
                    
                    plt.colorbar(im, ax=ax, label='H-bond presence')
                else:
                    ax.text(0.5, 0.5, 'No hydrogen bonds found', 
                           ha='center', va='center', transform=ax.transAxes,
                           fontsize=12)
            
            plt.tight_layout()
            plt.savefig(f'{output_prefix}_plots.png', dpi=300, bbox_inches='tight')
            print(f"\nPlots saved: {output_prefix}_plots.png")
            plt.show()
            
            # Create high-quality correlation function plot
            # if self.correlation_function is not None:
                # self._plot_correlation_high_quality(output_prefix)
        
    # def _plot_correlation_high_quality(self, output_prefix):
        # """
        # Create high-quality correlation function plot
        # """
        # times, C_tau = self.correlation_function
        
        # fig, ax = plt.subplots(figsize=(10, 8))
        # ax.plot(times, C_tau, 'b-', linewidth=3, label='C(τ)')
        
        # # Initialize for fit data saving
        # fit_total = None
        # fit_components = []
        
        # if self.lifetime_components is not None:
            # fit_total = np.zeros_like(times)
            # colors = ['orange', 'green', 'purple', 'brown']
            
            # for i, (A, tau) in enumerate(self.lifetime_components):
                # component = A * np.exp(-times / tau)
                # color = colors[i % len(colors)]
                # ax.plot(times, component, '--', linewidth=2, 
                       # color=color, label=f'Component {i+1}: τ={tau:.2f} ps')
                # fit_components.append(component)
                # fit_total += component
            
            # ax.plot(times, fit_total, 'r--', linewidth=3, label='Total fit')
            
            # # Save detailed fit data to separate file
            # with open(f'{output_prefix}_fit_components_data.txt', 'w') as f:
                # f.write("# Detailed fit components data\n")
                # f.write("# Time(ps)")
                # f.write("  Correlation")
                # f.write("  Fit_Total")
                # for i in range(len(self.lifetime_components)):
                    # f.write(f"  Fit_Component_{i+1}")
                # f.write("\n")
                
                # # Write data
                # for idx, t in enumerate(times):
                    # row = f"{t:.6f}  {C_tau[idx]:.6f}  {fit_total[idx]:.6f}"
                    # for comp in fit_components:
                        # row += f"  {comp[idx]:.6f}"
                    # f.write(row + "\n")
            
            # print(f"  Detailed fit components data saved to {output_prefix}_fit_components_data.txt")
            
            # # Detailed annotation
            # textstr = f'Analysis Results\n'
            # textstr += f'{"="*30}\n'
            # textstr += f'Weighted average lifetime: {self.average_lifetime:.2f} ps\n'
            
            # if self.correlation_function is not None:
                # integral = simpson(C_tau, times)
                # textstr += f'Integral lifetime: {integral:.2f} ps\n'
            
            # textstr += f'Tolerance time τ*: {self.tau_star} ps\n'
            # textstr += f'H-bond criteria:\n'
            # textstr += f'  H-A ≤ {self.d_h_cutoff} Å\n'
            # textstr += f'  D-H-A ≥ {self.angle_cutoff}°'
            
            # props = dict(boxstyle='round', facecolor='wheat', alpha=0.9, pad=0.5)
            # ax.text(0.03, 0.97, textstr, transform=ax.transAxes,
                   # fontsize=10, verticalalignment='top', bbox=props)
        
        # ax.set_xlabel('Time τ (ps)', fontsize=14)
        # ax.set_ylabel('Correlation function C(τ)', fontsize=14)
        # ax.set_title('Hydrogen Bond Lifetime Correlation Function', fontsize=16)
        # ax.grid(True, alpha=0.3, linestyle='--')
        # ax.legend(fontsize=11, loc='upper right')
        
        # plt.tight_layout()
        # plt.savefig(f'{output_prefix}_correlation_plot.png', dpi=300, bbox_inches='tight')
        # plt.close(fig)


def main():
    """
    Main function: Example usage with command line arguments
    """
    parser = argparse.ArgumentParser(description='Dynamic water hydrogen bond lifetime analysis')
    parser.add_argument('-t', '--topology', default='prod.tpr', help='Topology file (.gro, .pdb, .tpr)')
    parser.add_argument('-x', '--trajectory', default='prod.xtc', help='Trajectory file (.xtc, .trr)')
    parser.add_argument('-o', '--output', default='water_hbondlife_0-500F_0-6.7', help='Output file prefix') #输出文件名更改
    parser.add_argument('--dt', type=float, default=2.0, help='Time interval (ps/frame)')   #每帧间隔的时间2ps/20ps
    parser.add_argument('--start', type=int, default=0, help='Starting frame index')    #起始帧
    parser.add_argument('--end', type=int, default=500, help='Ending frame index')  #结束帧
    parser.add_argument('--stride', type=int, default=1, help='Frame stride') ###这里一般不轻易修改，会导致曲线不平滑
    parser.add_argument('--tau-star', type=float, default=15.0, help='Tolerance time τ* (ps)')   #容忍时间ps，先看氢键判定时序热图
    parser.add_argument('--max_lag', default=100)   #最大帧数，影响横坐标ps=max_lag * dt * stride
    parser.add_argument('--d-h-cutoff', type=float, default=2.5, help='H-A max distance (Å)')
    parser.add_argument('--angle-cutoff', type=float, default=150.0, help='D-H-A min angle (°)')
    parser.add_argument('--no-pbc', action='store_true', help='Disable PBC')
    parser.add_argument('--selection', type=str, 
                       default='byres name OW and prop z >= 0 and prop z <= 6.7',
                       help='Dynamic selection string (MDAnalysis syntax)')     #选区，遵循MDAnalysis语法
    
    args = parser.parse_args()
    
    # Create analyzer
    analyzer = DynamicWaterHBondLifetime(
        topology=args.topology,
        trajectory=args.trajectory,
        dt=args.dt,
        start_frame=args.start,
        end_frame=args.end,
        stride=args.stride,
        pbc=not args.no_pbc
    )
    
    # Set hydrogen bond criteria
    analyzer.set_hbond_criteria(
        d_h_cutoff=args.d_h_cutoff,
        angle_cutoff=args.angle_cutoff,
        tau_star=args.tau_star
    )
    
    # Set dynamic selections
    analyzer.set_dynamic_selections(
        donor_selection=args.selection,
        acceptor_selection=args.selection
    )
    
    # Run analysis
    analyzer.run_hbond_analysis()
    
    # Calculate correlation function
    max_lag = min(args.max_lag, analyzer.n_frames // 2)
    analyzer.calculate_intermittent_correlation(max_lag=max_lag)
    
    # Fit correlation function
    analyzer.fit_correlation_function(n_components=3)
    
    # Generate plots and save data
    analyzer.plot_results(output_prefix=args.output)
    
    print(f"\nAnalysis complete! Files saved with prefix: {args.output}_")


if __name__ == "__main__":    
    main()
    
    # # 基本使用
# python water_hbond_lifetime.py -t system.tpr -x md.xtc

# # 自定义选区
# python water_hbond_lifetime.py \
  # -t system.tpr \
  # -x md.xtc \
  # -o active_site \
  # --selection "resname SOL and name O and sphlayer 3.0 6.0 protein and resid 42" \
  # --tau-star 3.0 \
  # --d-h-cutoff 2.4 \
  # --start 1000 \
  # --end 5000

# # 不使用PBC
# python water_hbond_lifetime.py \
  # -t system.tpr \
  # -x md.xtc \
  # --no-pbc