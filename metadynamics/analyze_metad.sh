#!/bin/bash
# analyze_metad_20ns.sh - 20ns元动力学快速分析

echo "=== 20ns元动力学数据分析开始 ==="

# 1. 计算自由能面
echo "1. 计算自由能面..."
plumed sum_hills --hills HILLS --mintozero --outfile fes.dat

# 2. 分时间段计算自由能面（看收敛性）
echo "2. 分时间段计算自由能面..."
plumed sum_hills --hills HILLS --mintozero --stride 15000 --nohistory --outfile fes_stride.dat 2>/dev/null

# 3. 运行Python分析脚本
echo "3. 运行Python分析脚本..."
python analysis_20ns.py

echo "=== 分析完成 ==="
echo "生成的图表："
ls -la *.png
