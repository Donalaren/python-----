#!/usr/bin/env python3
# analysis_20ns.py - 20ns元动力学完整分析

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy import signal
import seaborn as sns

# 设置绘图样式
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'figure.figsize': (15, 10),
    'figure.dpi': 100,
})
sns.set_style("whitegrid")

class Metad20nsAnalysis:
    def __init__(self):
        # 读取数据
        self.load_data()
        
    def load_data(self):
        """加载所有数据文件"""
        print("正在加载数据...")
        
        # 1. 加载COLVAR
        try:
            self.colvar = pd.read_csv('COLVAR', delim_whitespace=True, 
                                      comment='#', header=None)
            # 假设列顺序：时间, cv1, bias, radius, contact_ice, contact_water, ch4_z, ice_z
            if len(self.colvar.columns) >= 8:
                self.colvar.columns = ['time', 'cv1', 'bias', 'radius', 
                                      'contact_ice', 'contact_water', 'ch4_z', 'ice_z'][:len(self.colvar.columns)]
            elif len(self.colvar.columns) >= 3:
                self.colvar.columns = ['time', 'cv1', 'bias'][:len(self.colvar.columns)]
            
            self.colvar['time_ns'] = self.colvar['time'] / 1000
            print(f"  COLVAR: {len(self.colvar)} 行, {self.colvar['time_ns'].max():.1f} ns")
        except Exception as e:
            print(f"  读取COLVAR失败: {e}")
            self.colvar = None
        
        # 2. 加载HILLS
        try:
            self.hills = pd.read_csv('HILLS', delim_whitespace=True, 
                                     comment='#', header=None)
            self.hills.columns = ['time', 'cv', 'sigma', 'height', 'biasfactor']
            self.hills['time_ns'] = self.hills['time'] / 1000
            print(f"  HILLS: {len(self.hills)} 个高斯")
        except Exception as e:
            print(f"  读取HILLS失败: {e}")
            self.hills = None
        
        # 3. 加载自由能面
        try:
            self.fes = np.loadtxt('fes.dat')
            print(f"  FES: {len(self.fes)} 个点")
        except:
            print("  读取fes.dat失败")
            self.fes = None
    
    def plot_all_summary(self):
        """绘制综合分析总图"""
        fig = plt.figure(figsize=(16, 12))
        
        # 1. CV随时间变化（左上）
        ax1 = plt.subplot(3, 3, 1)
        if self.colvar is not None:
            ax1.plot(self.colvar['time_ns'], self.colvar['cv1'], 'b-', alpha=0.5, linewidth=0.5)
            # 添加移动平均
            window = min(200, len(self.colvar)//10)
            if window > 10:
                rolling_mean = self.colvar['cv1'].rolling(window=window).mean()
                ax1.plot(self.colvar['time_ns'], rolling_mean, 'r-', linewidth=1.5, 
                        label=f'移动平均({window}点)')
                ax1.legend(fontsize=8)
            
            # 标记关键区域
            ax1.axhline(y=0.5, color='g', linestyle='--', alpha=0.3, linewidth=0.5)
            ax1.axhline(y=2.0, color='r', linestyle='--', alpha=0.3, linewidth=0.5)
            ax1.text(0.5, 0.55, '界面边界', transform=ax1.transAxes, fontsize=8, color='g')
            ax1.text(0.5, 0.85, '气相边界', transform=ax1.transAxes, fontsize=8, color='r')
            
            ax1.set_xlabel('时间 (ns)')
            ax1.set_ylabel('CV: 距离冰面 (nm)')
            ax1.set_title('CV随时间变化')
            ax1.grid(True, alpha=0.3)
        
        # 2. CV分布直方图（中上）
        ax2 = plt.subplot(3, 3, 2)
        if self.colvar is not None:
            hist, bins, patches = ax2.hist(self.colvar['cv1'], bins=50, 
                                          density=True, alpha=0.6, color='blue')
            ax2.set_xlabel('CV值 (nm)')
            ax2.set_ylabel('概率密度')
            ax2.set_title('CV值分布')
            ax2.grid(True, alpha=0.3)
            
            # 从分布估计自由能
            bin_centers = (bins[:-1] + bins[1:]) / 2
            kT = 2.577  # 260 K
            free_energy_est = -kT * np.log(hist + 1e-10)
            free_energy_est -= np.min(free_energy_est)
            
            ax2_twin = ax2.twinx()
            ax2_twin.plot(bin_centers, free_energy_est, 'r-', linewidth=2, alpha=0.7)
            ax2_twin.set_ylabel('估计自由能 (kJ/mol)', color='r')
            ax2_twin.tick_params(axis='y', labelcolor='r')
        
        # 3. 自由能面（右上）
        ax3 = plt.subplot(3, 3, 3)
        if self.fes is not None:
            ax3.plot(self.fes[:, 0], self.fes[:, 1], 'b-', linewidth=2)
            ax3.set_xlabel('距离冰面 (nm)')
            ax3.set_ylabel('自由能 (kJ/mol)')
            ax3.set_title('自由能面 (20 ns)')
            
            # 标记极小值
            minima_idx = signal.argrelextrema(self.fes[:, 1], np.less)[0]
            for idx in minima_idx[:3]:  # 只标记前3个极小值
                ax3.plot(self.fes[idx, 0], self.fes[idx, 1], 'ro', markersize=6)
                ax3.text(self.fes[idx, 0], self.fes[idx, 1] + 0.3, 
                        f'{self.fes[idx, 1]:.1f}', fontsize=8, ha='center')
            
            ax3.grid(True, alpha=0.3)
        
        # 4. 偏置势随时间变化（中左）
        ax4 = plt.subplot(3, 3, 4)
        if self.colvar is not None and 'bias' in self.colvar.columns:
            ax4.plot(self.colvar['time_ns'], self.colvar['bias'], 'g-', alpha=0.7)
            ax4.set_xlabel('时间 (ns)')
            ax4.set_ylabel('偏置势 (kJ/mol)')
            ax4.set_title('元动力学偏置势')
            ax4.grid(True, alpha=0.3)
            
            # 计算偏置势增长率
            if len(self.colvar) > 10:
                bias_growth = self.colvar['bias'].iloc[-1] - self.colvar['bias'].iloc[0]
                ax4.text(0.05, 0.95, f'总增长: {bias_growth:.1f} kJ/mol',
                        transform=ax4.transAxes, fontsize=9, 
                        verticalalignment='top', backgroundcolor='white')
        
        # 5. 高斯高度随时间变化（中中）
        ax5 = plt.subplot(3, 3, 5)
        if self.hills is not None:
            ax5.plot(self.hills['time_ns'], self.hills['height'], 'orange', 
                    alpha=0.7, linewidth=1)
            ax5.set_xlabel('时间 (ns)')
            ax5.set_ylabel('高斯高度 (kJ/mol)')
            ax5.set_title('高斯高度衰减')
            ax5.grid(True, alpha=0.3)
            
            # 计算高度衰减
            if len(self.hills) > 10:
                initial_height = self.hills['height'].iloc[0]
                final_height = self.hills['height'].iloc[-1]
                decay_ratio = final_height / initial_height
                ax5.text(0.05, 0.95, f'衰减比: {decay_ratio:.2f}',
                        transform=ax5.transAxes, fontsize=9,
                        verticalalignment='top', backgroundcolor='white')
        
        # 6. 高斯位置分布（中右）
        ax6 = plt.subplot(3, 3, 6)
        if self.hills is not None:
            # 散点图：高斯位置 vs 时间，颜色表示高度
            scatter = ax6.scatter(self.hills['time_ns'], self.hills['cv'],
                                 c=self.hills['height'], cmap='viridis',
                                 s=10, alpha=0.6)
            ax6.set_xlabel('时间 (ns)')
            ax6.set_ylabel('高斯中心位置 (nm)')
            ax6.set_title('高斯位置分布')
            ax6.grid(True, alpha=0.3)
            plt.colorbar(scatter, ax=ax6).set_label('高斯高度')
        
        # 7. 接触数随时间变化（下左）
        ax7 = plt.subplot(3, 3, 7)
        if self.colvar is not None and 'contact_ice' in self.colvar.columns:
            if 'contact_water' in self.colvar.columns:
                ax7.plot(self.colvar['time_ns'], self.colvar['contact_ice'], 
                        'b-', alpha=0.5, label='与冰接触', linewidth=0.5)
                ax7.plot(self.colvar['time_ns'], self.colvar['contact_water'], 
                        'r-', alpha=0.5, label='与水接触', linewidth=0.5)
                ax7.legend(fontsize=8)
            else:
                ax7.plot(self.colvar['time_ns'], self.colvar['contact_ice'], 
                        'b-', alpha=0.5, linewidth=0.5)
            
            ax7.set_xlabel('时间 (ns)')
            ax7.set_ylabel('配位数')
            ax7.set_title('接触数随时间变化')
            ax7.grid(True, alpha=0.3)
        
        # 8. 甲烷绝对位置（下中）
        ax8 = plt.subplot(3, 3, 8)
        if self.colvar is not None and 'ch4_z' in self.colvar.columns:
            ax8.plot(self.colvar['time_ns'], self.colvar['ch4_z'], 
                    'purple', alpha=0.5, linewidth=0.5, label='甲烷Z')
            
            if 'ice_z' in self.colvar.columns:
                ax8.plot(self.colvar['time_ns'], self.colvar['ice_z'], 
                        'brown', alpha=0.5, linewidth=0.5, label='冰面Z')
                ax8.legend(fontsize=8)
            
            ax8.set_xlabel('时间 (ns)')
            ax8.set_ylabel('Z坐标 (nm)')
            ax8.set_title('甲烷和冰面位置')
            ax8.grid(True, alpha=0.3)
        
        # 9. 自由能面收敛性（下右）
        ax9 = plt.subplot(3, 3, 9)
        try:
            # 尝试加载不同时间段的自由能面
            colors = plt.cm.viridis(np.linspace(0, 1, 4))
            labels = ['5 ns', '10 ns', '15 ns', '20 ns']
            
            for i, t in enumerate([5, 10, 15, 20]):
                fes_file = f'fes_{t}ns.dat'
                try:
                    fes_partial = np.loadtxt(fes_file)
                    ax9.plot(fes_partial[:, 0], fes_partial[:, 1], 
                            color=colors[i], label=labels[i], alpha=0.7)
                except:
                    pass
            
            ax9.set_xlabel('距离冰面 (nm)')
            ax9.set_ylabel('自由能 (kJ/mol)')
            ax9.set_title('自由能面收敛性')
            ax9.legend(fontsize=8)
            ax9.grid(True, alpha=0.3)
        except:
            ax9.text(0.5, 0.5, '无法绘制收敛性', 
                    ha='center', va='center', transform=ax9.transAxes)
        
        plt.tight_layout()
        plt.savefig('summary_20ns.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def analyze_key_metrics(self):
        """分析关键指标"""
        print("\n=== 关键指标分析 ===")
        
        if self.colvar is not None:
            # 1. CV统计
            cv_mean = self.colvar['cv1'].mean()
            cv_std = self.colvar['cv1'].std()
            cv_min = self.colvar['cv1'].min()
            cv_max = self.colvar['cv1'].max()
            
            print(f"CV统计:")
            print(f"  平均值: {cv_mean:.2f} nm")
            print(f"  标准差: {cv_std:.2f} nm")
            print(f"  范围: {cv_min:.2f} 到 {cv_max:.2f} nm")
            
            # 2. 区域概率
            gas_prob = (self.colvar['cv1'] > 2.0).sum() / len(self.colvar) * 100
            interface_prob = (self.colvar['cv1'] < 0.5).sum() / len(self.colvar) * 100
            water_prob = 100 - gas_prob - interface_prob
            
            print(f"\n甲烷在各区域的概率:")
            print(f"  气相 (CV>2.0nm): {gas_prob:.1f}%")
            print(f"  预融水层: {water_prob:.1f}%")
            print(f"  冰-水界面 (CV<0.5nm): {interface_prob:.1f}%")
            
            # 3. 如果自由能面存在，分析极小值
            if self.fes is not None:
                cv_vals = self.fes[:, 0]
                f_vals = self.fes[:, 1]
                
                # 找到极小值
                minima_idx = signal.argrelextrema(f_vals, np.less)[0]
                
                print(f"\n自由能面分析:")
                print(f"  找到 {len(minima_idx)} 个极小值")
                
                for i, idx in enumerate(minima_idx[:3]):  # 只显示前3个
                    print(f"  极小值{i+1}: CV={cv_vals[idx]:.2f} nm, F={f_vals[idx]:.2f} kJ/mol")
                
                # 计算自由能差
                gas_mask = cv_vals > 2.0
                interface_mask = cv_vals < 0.5
                
                if np.any(gas_mask) and np.any(interface_mask):
                    f_gas = np.min(f_vals[gas_mask])
                    f_interface = np.min(f_vals[interface_mask])
                    deltaG = f_interface - f_gas
                    
                    print(f"  自由能差 ΔG(界面-气相): {deltaG:.2f} kJ/mol")
                    
                    # 转换为概率比
                    kT = 2.577
                    prob_ratio = np.exp(-deltaG/kT)
                    print(f"  界面/气相概率比: {prob_ratio:.2f}")
        
        # 4. 元动力学性能
        if self.hills is not None:
            print(f"\n元动力学性能:")
            print(f"  总高斯数: {len(self.hills)}")
            print(f"  高斯添加频率: {len(self.hills)/20:.0f} 个/ns")
            
            if len(self.hills) > 10:
                h_initial = self.hills['height'].iloc[0]
                h_final = self.hills['height'].iloc[-1]
                h_decay = (h_initial - h_final) / h_initial * 100
                print(f"  高斯高度衰减: {h_decay:.1f}%")
    
    def plot_detailed_analysis(self):
        """绘制详细分析图"""
        # 图1: CV时间序列的精细分析
        if self.colvar is not None:
            fig, axes = plt.subplots(2, 2, figsize=(12, 8))
            
            # 1.1 CV时间序列 + 区域标记
            ax = axes[0, 0]
            time = self.colvar['time_ns']
            cv = self.colvar['cv1']
            
            ax.plot(time, cv, 'b-', alpha=0.3, linewidth=0.5)
            
            # 用颜色填充不同区域
            ymin, ymax = ax.get_ylim()
            ax.fill_between(time, ymin, ymax, where=(cv < 0.5), 
                           color='red', alpha=0.1, label='界面')
            ax.fill_between(time, ymin, ymax, where=((cv >= 0.5) & (cv <= 2.0)), 
                           color='green', alpha=0.1, label='预融水层')
            ax.fill_between(time, ymin, ymax, where=(cv > 2.0), 
                           color='blue', alpha=0.1, label='气相')
            
            # 重新绘制CV曲线在前景
            ax.plot(time, cv, 'b-', alpha=0.5, linewidth=0.5)
            
            ax.set_xlabel('时间 (ns)')
            ax.set_ylabel('CV: 距离冰面 (nm)')
            ax.set_title('CV随时间变化 + 区域标记')
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
            
            # 1.2 CV自相关函数
            ax = axes[0, 1]
            if len(cv) > 100:
                # 计算自相关
                max_lag = min(1000, len(cv)//2)
                autocorr = []
                for lag in range(1, max_lag, 10):
                    autocorr.append(np.corrcoef(cv[:-lag], cv[lag:])[0, 1])
                
                lags = np.arange(1, max_lag, 10)
                ax.plot(lags/100, autocorr, 'b-')  # 转换为ns
                ax.axhline(y=0, color='k', linestyle='--', alpha=0.5)
                ax.set_xlabel('时间延迟 (ns)')
                ax.set_ylabel('自相关')
                ax.set_title('CV自相关函数')
                ax.grid(True, alpha=0.3)
            
            # 1.3 自由能面与CV分布对比
            ax = axes[1, 0]
            if self.fes is not None:
                # 自由能面
                ax.plot(self.fes[:, 0], self.fes[:, 1], 'b-', linewidth=2, label='自由能面')
                ax.set_xlabel('距离冰面 (nm)')
                ax.set_ylabel('自由能 (kJ/mol)', color='b')
                ax.tick_params(axis='y', labelcolor='b')
                
                # CV分布（第二个y轴）
                if self.colvar is not None:
                    ax2 = ax.twinx()
                    hist, bins = np.histogram(self.colvar['cv1'], bins=50, density=True)
                    bin_centers = (bins[:-1] + bins[1:]) / 2
                    ax2.bar(bin_centers, hist, width=bins[1]-bins[0], 
                           alpha=0.3, color='orange', label='CV分布')
                    ax2.set_ylabel('概率密度', color='orange')
                    ax2.tick_params(axis='y', labelcolor='orange')
                
                ax.set_title('自由能面与CV分布对比')
                ax.grid(True, alpha=0.3)
            
            # 1.4 高斯位置的热图
            ax = axes[1, 1]
            if self.hills is not None:
                # 创建二维直方图
                hist, x_edges, y_edges = np.histogram2d(
                    self.hills['time_ns'], self.hills['cv'], 
                    bins=(50, 50), density=True
                )
                
                im = ax.imshow(hist.T, aspect='auto', origin='lower',
                              extent=[self.hills['time_ns'].min(), self.hills['time_ns'].max(),
                                      self.hills['cv'].min(), self.hills['cv'].max()],
                              cmap='hot', alpha=0.8)
                ax.set_xlabel('时间 (ns)')
                ax.set_ylabel('高斯中心位置 (nm)')
                ax.set_title('高斯位置分布热图')
                plt.colorbar(im, ax=ax).set_label('密度')
            
            plt.tight_layout()
            plt.savefig('detailed_analysis.png', dpi=300, bbox_inches='tight')
            plt.show()
    
    def generate_report(self):
        """生成分析报告"""
        report = f"""
# 20ns元动力学模拟分析报告

## 模拟概况
- 模拟时间: {self.colvar['time_ns'].max():.1f} ns (如果colvar存在)
- 总步数: {len(self.colvar) if self.colvar is not None else 'N/A'}
- 高斯总数: {len(self.hills) if self.hills is not None else 'N/A'}

## 初步发现
1. CV平均值: {self.colvar['cv1'].mean():.2f} nm (如果数据存在)
2. CV探索范围: {self.colvar['cv1'].max() - self.colvar['cv1'].min():.2f} nm (如果数据存在)
3. 偏置势总增长: {self.colvar['bias'].iloc[-1] - self.colvar['bias'].iloc[0]:.1f} kJ/mol (如果数据存在)

## 建议
1. **如果自由能面已收敛** (最后5ns的自由能面变化<1 kJ/mol):
   - 可以计算更精细的自由能面
   - 进行热力学分解分析

2. **如果未充分收敛**:
   - 建议继续模拟至少50-100 ns
   - 考虑调整元动力学参数:
     * 减小PACE (如从500减到200)
     * 增加HEIGHT (如从0.5增到1.0)

3. **下一步分析**:
   - 计算收敛性指标 (使用块平均法)
   - 分析自由能极小值的结构特征
   - 进行对照模拟 (无甲烷情况)

生成时间: {pd.Timestamp.now()}
"""
        
        with open('analysis_report_20ns.md', 'w') as f:
            f.write(report)
        
        print("分析报告已保存到 analysis_report_20ns.md")

def main():
    """主函数"""
    print("开始20ns元动力学数据分析...")
    
    # 创建分析对象
    analyzer = Metad20nsAnalysis()
    
    # 执行分析
    analyzer.plot_all_summary()
    analyzer.plot_detailed_analysis()
    analyzer.analyze_key_metrics()
    analyzer.generate_report()
    
    print("\n分析完成！")
    print("主要输出文件:")
    print("  summary_20ns.png - 综合分析总图")
    print("  detailed_analysis.png - 详细分析图")
    print("  fes.dat - 自由能面数据")
    print("  fes_5ns.dat, fes_10ns.dat, ... - 分时间段自由能面")
    print("  analysis_report_20ns.md - 分析报告")

if __name__ == "__main__":
    main()