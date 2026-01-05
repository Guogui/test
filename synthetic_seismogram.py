"""
合成地震记录生成与可视化
Synthetic Seismogram Generation and Visualization

本程序实现了合成地震记录的完整流程：
1. 定义地层模型（速度、密度、厚度）
2. 计算波阻抗和反射系数
3. 生成Ricker子波
4. 通过褶积生成合成地震记录
5. 可视化结果并验证

作者: Seismic Analysis Tool
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import convolve
import matplotlib

# 设置中文字体支持
matplotlib.rcParams['font.family'] = ['DejaVu Sans', 'sans-serif']
matplotlib.rcParams['axes.unicode_minus'] = False


def ricker_wavelet(f, dt, length):
    """
    生成Ricker子波（墨西哥帽子波）
    
    参数:
        f: 主频 (Hz)
        dt: 采样间隔 (s)
        length: 子波长度 (s)
    
    返回:
        t: 时间轴
        wavelet: Ricker子波
    """
    t = np.arange(-length/2, length/2, dt)
    # Ricker子波公式
    a = (np.pi * f * t) ** 2
    wavelet = (1 - 2 * a) * np.exp(-a)
    return t, wavelet


def create_layer_model():
    """
    创建地层模型
    
    返回:
        layers: 包含每层参数的字典列表
            - depth: 层顶深度 (m)
            - thickness: 厚度 (m)
            - vp: P波速度 (m/s)
            - density: 密度 (kg/m³)
            - name: 地层名称
    """
    layers = [
        {'depth': 0, 'thickness': 200, 'vp': 2000, 'density': 2100, 'name': 'Weathered Layer'},
        {'depth': 200, 'thickness': 300, 'vp': 2500, 'density': 2200, 'name': 'Sandstone 1'},
        {'depth': 500, 'thickness': 150, 'vp': 3200, 'density': 2400, 'name': 'Shale 1'},
        {'depth': 650, 'thickness': 200, 'vp': 2800, 'density': 2300, 'name': 'Sandstone 2'},
        {'depth': 850, 'thickness': 250, 'vp': 3500, 'density': 2500, 'name': 'Limestone'},
        {'depth': 1100, 'thickness': 180, 'vp': 2600, 'density': 2250, 'name': 'Sandstone 3'},
        {'depth': 1280, 'thickness': 220, 'vp': 3800, 'density': 2600, 'name': 'Shale 2'},
        {'depth': 1500, 'thickness': 500, 'vp': 4200, 'density': 2700, 'name': 'Basement'},
    ]
    return layers


def calculate_acoustic_impedance(layers):
    """
    计算波阻抗
    
    参数:
        layers: 地层模型
    
    返回:
        impedance: 各层波阻抗
    """
    impedance = []
    for layer in layers:
        Z = layer['vp'] * layer['density']
        impedance.append(Z)
    return np.array(impedance)


def calculate_reflection_coefficients(impedance):
    """
    计算反射系数
    
    R = (Z2 - Z1) / (Z2 + Z1)
    
    参数:
        impedance: 波阻抗数组
    
    返回:
        rc: 反射系数数组
    """
    rc = []
    for i in range(len(impedance) - 1):
        Z1 = impedance[i]
        Z2 = impedance[i + 1]
        R = (Z2 - Z1) / (Z2 + Z1)
        rc.append(R)
    return np.array(rc)


def depth_to_time(layers):
    """
    将深度转换为双程旅行时
    
    参数:
        layers: 地层模型
    
    返回:
        twt: 各界面的双程旅行时 (s)
    """
    twt = [0]  # 地表时间为0
    cumulative_time = 0
    
    for layer in layers[:-1]:  # 排除最后一层（半空间）
        # 双程旅行时 = 2 * 厚度 / 速度
        travel_time = 2 * layer['thickness'] / layer['vp']
        cumulative_time += travel_time
        twt.append(cumulative_time)
    
    return np.array(twt)


def create_rc_series(rc, twt, dt, total_time):
    """
    创建反射系数序列（时间域）
    
    参数:
        rc: 反射系数
        twt: 双程旅行时
        dt: 采样间隔
        total_time: 总记录时间
    
    返回:
        t: 时间轴
        rc_series: 反射系数序列
    """
    n_samples = int(total_time / dt)
    t = np.arange(n_samples) * dt
    rc_series = np.zeros(n_samples)
    
    for i, time in enumerate(twt[1:]):  # 跳过地表
        sample_idx = int(time / dt)
        if sample_idx < n_samples:
            rc_series[sample_idx] = rc[i]
    
    return t, rc_series


def synthetic_seismogram(rc_series, wavelet):
    """
    通过褶积生成合成地震记录
    
    参数:
        rc_series: 反射系数序列
        wavelet: 地震子波
    
    返回:
        seismogram: 合成地震记录
    """
    seismogram = convolve(rc_series, wavelet, mode='same')
    return seismogram


def add_noise(seismogram, snr_db=20):
    """
    添加高斯白噪声
    
    参数:
        seismogram: 合成地震记录
        snr_db: 信噪比 (dB)
    
    返回:
        noisy_seismogram: 带噪声的地震记录
    """
    signal_power = np.mean(seismogram ** 2)
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = np.sqrt(noise_power) * np.random.randn(len(seismogram))
    noisy_seismogram = seismogram + noise
    return noisy_seismogram


def plot_results(layers, impedance, rc, twt, t_wavelet, wavelet, 
                 t, rc_series, seismogram, noisy_seismogram, save_path='synthetic_seismogram_result.png'):
    """
    绘制综合结果图
    """
    fig = plt.figure(figsize=(18, 12))
    
    # 1. 地层模型和速度-密度曲线
    ax1 = fig.add_subplot(2, 4, 1)
    depths = [layer['depth'] for layer in layers]
    depths.append(layers[-1]['depth'] + layers[-1]['thickness'])
    velocities = [layer['vp'] for layer in layers]
    velocities.append(layers[-1]['vp'])
    
    for i, layer in enumerate(layers):
        ax1.fill_between([0, layer['vp']], 
                         layer['depth'], 
                         layer['depth'] + layer['thickness'],
                         alpha=0.6, label=layer['name'])
    ax1.step(velocities, depths, 'k-', linewidth=2, where='post')
    ax1.set_xlabel('P-wave Velocity (m/s)', fontsize=10)
    ax1.set_ylabel('Depth (m)', fontsize=10)
    ax1.set_title('(a) Velocity Model', fontsize=12, fontweight='bold')
    ax1.invert_yaxis()
    ax1.set_xlim([0, 5000])
    ax1.grid(True, alpha=0.3)
    
    # 2. 密度曲线
    ax2 = fig.add_subplot(2, 4, 2)
    densities = [layer['density'] for layer in layers]
    densities.append(layers[-1]['density'])
    
    for i, layer in enumerate(layers):
        ax2.fill_betweenx([layer['depth'], layer['depth'] + layer['thickness']], 
                          0, layer['density'],
                          alpha=0.6)
    ax2.step(densities, depths, 'k-', linewidth=2, where='post')
    ax2.set_xlabel('Density (kg/m³)', fontsize=10)
    ax2.set_ylabel('Depth (m)', fontsize=10)
    ax2.set_title('(b) Density Model', fontsize=12, fontweight='bold')
    ax2.invert_yaxis()
    ax2.set_xlim([1800, 3000])
    ax2.grid(True, alpha=0.3)
    
    # 3. 波阻抗
    ax3 = fig.add_subplot(2, 4, 3)
    imp_plot = list(impedance) + [impedance[-1]]
    ax3.step(np.array(imp_plot)/1e6, depths, 'b-', linewidth=2, where='post')
    ax3.fill_betweenx(depths, 0, np.array(imp_plot)/1e6, alpha=0.3, step='post')
    ax3.set_xlabel('Acoustic Impedance (×10⁶ kg/m²/s)', fontsize=10)
    ax3.set_ylabel('Depth (m)', fontsize=10)
    ax3.set_title('(c) Acoustic Impedance', fontsize=12, fontweight='bold')
    ax3.invert_yaxis()
    ax3.grid(True, alpha=0.3)
    
    # 4. 反射系数（深度域）
    ax4 = fig.add_subplot(2, 4, 4)
    interface_depths = [layer['depth'] + layer['thickness'] for layer in layers[:-1]]
    ax4.stem(rc, interface_depths, linefmt='b-', markerfmt='bo', basefmt='k-')
    ax4.axvline(x=0, color='k', linestyle='--', alpha=0.5)
    ax4.set_xlabel('Reflection Coefficient', fontsize=10)
    ax4.set_ylabel('Depth (m)', fontsize=10)
    ax4.set_title('(d) Reflection Coefficients', fontsize=12, fontweight='bold')
    ax4.invert_yaxis()
    ax4.set_xlim([-0.3, 0.3])
    ax4.grid(True, alpha=0.3)
    
    # 5. Ricker子波
    ax5 = fig.add_subplot(2, 4, 5)
    ax5.plot(t_wavelet * 1000, wavelet, 'b-', linewidth=2)
    ax5.fill_between(t_wavelet * 1000, 0, wavelet, where=(wavelet > 0), 
                     color='red', alpha=0.5, label='Positive')
    ax5.fill_between(t_wavelet * 1000, 0, wavelet, where=(wavelet < 0), 
                     color='blue', alpha=0.5, label='Negative')
    ax5.axhline(y=0, color='k', linestyle='-', alpha=0.5)
    ax5.set_xlabel('Time (ms)', fontsize=10)
    ax5.set_ylabel('Amplitude', fontsize=10)
    ax5.set_title('(e) Ricker Wavelet (25 Hz)', fontsize=12, fontweight='bold')
    ax5.legend(loc='upper right')
    ax5.grid(True, alpha=0.3)
    
    # 6. 反射系数序列（时间域）
    ax6 = fig.add_subplot(2, 4, 6)
    ax6.stem(t * 1000, rc_series, linefmt='b-', markerfmt='bo', basefmt='k-')
    ax6.set_xlabel('Two-Way Travel Time (ms)', fontsize=10)
    ax6.set_ylabel('Reflection Coefficient', fontsize=10)
    ax6.set_title('(f) RC Series (Time Domain)', fontsize=12, fontweight='bold')
    ax6.set_xlim([0, max(t) * 1000])
    ax6.grid(True, alpha=0.3)
    
    # 7. 合成地震记录（无噪声）
    ax7 = fig.add_subplot(2, 4, 7)
    ax7.plot(seismogram, t * 1000, 'k-', linewidth=1)
    ax7.fill_betweenx(t * 1000, 0, seismogram, where=(seismogram > 0), 
                      color='red', alpha=0.7)
    ax7.fill_betweenx(t * 1000, 0, seismogram, where=(seismogram < 0), 
                      color='blue', alpha=0.7)
    ax7.axvline(x=0, color='k', linestyle='--', alpha=0.5)
    ax7.set_xlabel('Amplitude', fontsize=10)
    ax7.set_ylabel('Two-Way Travel Time (ms)', fontsize=10)
    ax7.set_title('(g) Synthetic Seismogram', fontsize=12, fontweight='bold')
    ax7.invert_yaxis()
    ax7.grid(True, alpha=0.3)
    
    # 8. 合成地震记录（带噪声）
    ax8 = fig.add_subplot(2, 4, 8)
    ax8.plot(noisy_seismogram, t * 1000, 'k-', linewidth=0.8)
    ax8.fill_betweenx(t * 1000, 0, noisy_seismogram, where=(noisy_seismogram > 0), 
                      color='red', alpha=0.5)
    ax8.fill_betweenx(t * 1000, 0, noisy_seismogram, where=(noisy_seismogram < 0), 
                      color='blue', alpha=0.5)
    ax8.axvline(x=0, color='k', linestyle='--', alpha=0.5)
    ax8.set_xlabel('Amplitude', fontsize=10)
    ax8.set_ylabel('Two-Way Travel Time (ms)', fontsize=10)
    ax8.set_title('(h) With Noise (SNR=20dB)', fontsize=12, fontweight='bold')
    ax8.invert_yaxis()
    ax8.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Result saved to: {save_path}")


def plot_wiggle_traces(t, seismogram, n_traces=10, save_path='wiggle_display.png'):
    """
    绘制多道地震记录（波形显示）
    """
    fig, ax = plt.subplots(figsize=(14, 10))
    
    # 生成多道记录（添加随机变化模拟实际数据）
    traces = []
    for i in range(n_traces):
        # 添加小的随机时移和振幅变化
        time_shift = np.random.randint(-5, 6)
        amp_factor = 1 + 0.1 * np.random.randn()
        trace = np.roll(seismogram, time_shift) * amp_factor
        # 添加少量噪声
        trace = add_noise(trace, snr_db=25)
        traces.append(trace)
    
    traces = np.array(traces)
    
    # 归一化
    max_amp = np.max(np.abs(traces))
    traces_norm = traces / max_amp * 0.4  # 缩放因子
    
    # 绘制波形
    for i in range(n_traces):
        trace_offset = i + traces_norm[i]
        ax.plot(t * 1000, trace_offset, 'k-', linewidth=0.8)
        ax.fill_betweenx(t * 1000, i, trace_offset, where=(traces_norm[i] > 0), 
                        color='black', alpha=0.8)
    
    ax.set_xlim([-0.5, n_traces + 0.5])
    ax.set_ylim([max(t) * 1000, 0])
    ax.set_xlabel('Trace Number', fontsize=12)
    ax.set_ylabel('Two-Way Travel Time (ms)', fontsize=12)
    ax.set_title('Synthetic Seismic Section (Wiggle Display)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # 添加道号标签
    ax.set_xticks(range(n_traces))
    ax.set_xticklabels([f'Trace {i+1}' for i in range(n_traces)], rotation=45)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Wiggle display saved to: {save_path}")


def plot_verification(layers, t, seismogram, twt, save_path='verification.png'):
    """
    验证图：将合成地震记录与地层模型对比
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 10), sharey=True)
    
    # 1. 地层模型
    ax1 = axes[0]
    colors = plt.cm.tab10(np.linspace(0, 1, len(layers)))
    
    for i, layer in enumerate(layers):
        depth_top = layer['depth']
        depth_bottom = layer['depth'] + layer['thickness']
        ax1.fill_between([0, 1], depth_top, depth_bottom, 
                        color=colors[i], alpha=0.7, edgecolor='black')
        ax1.text(0.5, (depth_top + depth_bottom) / 2, layer['name'], 
                ha='center', va='center', fontsize=9, fontweight='bold')
    
    ax1.set_xlim([0, 1])
    ax1.set_ylim([2000, 0])
    ax1.set_title('Layer Model', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Depth (m)', fontsize=11)
    ax1.set_xticks([])
    
    # 2. 速度和密度
    ax2 = axes[1]
    depths = []
    vp_values = []
    density_values = []
    
    for layer in layers:
        depths.extend([layer['depth'], layer['depth'] + layer['thickness']])
        vp_values.extend([layer['vp'], layer['vp']])
        density_values.extend([layer['density'], layer['density']])
    
    ax2.plot(vp_values, depths, 'b-', linewidth=2, label='Vp (m/s)')
    ax2_twin = ax2.twiny()
    ax2_twin.plot(density_values, depths, 'r--', linewidth=2, label='Density (kg/m³)')
    
    ax2.set_xlabel('P-wave Velocity (m/s)', color='blue', fontsize=10)
    ax2_twin.set_xlabel('Density (kg/m³)', color='red', fontsize=10)
    ax2.set_title('Velocity & Density', fontsize=12, fontweight='bold')
    ax2.tick_params(axis='x', colors='blue')
    ax2_twin.tick_params(axis='x', colors='red')
    ax2.grid(True, alpha=0.3)
    
    # 3. 合成地震记录（转换到深度域显示）
    ax3 = axes[2]
    
    # 简单的时间-深度转换（用于显示）
    # 使用平均速度近似
    avg_velocity = np.mean([layer['vp'] for layer in layers])
    depth_axis = t * avg_velocity / 2  # 双程时间转深度
    
    ax3.plot(seismogram, depth_axis, 'k-', linewidth=1)
    ax3.fill_betweenx(depth_axis, 0, seismogram, where=(seismogram > 0), 
                      color='red', alpha=0.7)
    ax3.fill_betweenx(depth_axis, 0, seismogram, where=(seismogram < 0), 
                      color='blue', alpha=0.7)
    
    # 标记界面位置
    for i, layer in enumerate(layers[:-1]):
        interface_depth = layer['depth'] + layer['thickness']
        ax3.axhline(y=interface_depth, color='green', linestyle='--', alpha=0.5)
    
    ax3.axvline(x=0, color='k', linestyle='--', alpha=0.5)
    ax3.set_xlabel('Amplitude', fontsize=10)
    ax3.set_title('Synthetic Seismogram\n(Depth Domain)', fontsize=12, fontweight='bold')
    ax3.set_ylim([2000, 0])
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Verification plot saved to: {save_path}")


def print_model_info(layers, impedance, rc, twt):
    """
    打印地层模型信息
    """
    print("\n" + "="*80)
    print("SYNTHETIC SEISMOGRAM GENERATION - MODEL INFORMATION")
    print("="*80)
    
    print("\n1. LAYER MODEL:")
    print("-"*80)
    print(f"{'Layer':<15} {'Depth(m)':<12} {'Thickness(m)':<14} {'Vp(m/s)':<12} {'Density(kg/m³)':<16}")
    print("-"*80)
    for layer in layers:
        print(f"{layer['name']:<15} {layer['depth']:<12} {layer['thickness']:<14} {layer['vp']:<12} {layer['density']:<16}")
    
    print("\n2. ACOUSTIC IMPEDANCE:")
    print("-"*50)
    for i, layer in enumerate(layers):
        print(f"{layer['name']:<15}: Z = {impedance[i]/1e6:.3f} × 10⁶ kg/m²/s")
    
    print("\n3. REFLECTION COEFFICIENTS:")
    print("-"*50)
    for i in range(len(rc)):
        interface = f"{layers[i]['name']} / {layers[i+1]['name']}"
        polarity = "Positive" if rc[i] > 0 else "Negative"
        print(f"Interface {i+1}: {interface:<30} R = {rc[i]:+.4f} ({polarity})")
    
    print("\n4. TWO-WAY TRAVEL TIMES:")
    print("-"*50)
    for i, time in enumerate(twt[1:], 1):
        print(f"Interface {i}: TWT = {time*1000:.2f} ms")
    
    print("\n" + "="*80)


def main():
    """
    主函数：执行完整的合成地震记录流程
    """
    print("\n" + "="*80)
    print("SYNTHETIC SEISMOGRAM GENERATION AND VISUALIZATION")
    print("="*80)
    
    # 参数设置
    dt = 0.001          # 采样间隔 (s) = 1 ms
    total_time = 1.5    # 总记录时间 (s)
    wavelet_freq = 25   # 子波主频 (Hz)
    wavelet_length = 0.2  # 子波长度 (s)
    
    print(f"\nParameters:")
    print(f"  - Sample interval: {dt*1000} ms")
    print(f"  - Total record time: {total_time} s")
    print(f"  - Wavelet frequency: {wavelet_freq} Hz")
    print(f"  - Wavelet length: {wavelet_length*1000} ms")
    
    # Step 1: 创建地层模型
    print("\n[Step 1] Creating layer model...")
    layers = create_layer_model()
    
    # Step 2: 计算波阻抗
    print("[Step 2] Calculating acoustic impedance...")
    impedance = calculate_acoustic_impedance(layers)
    
    # Step 3: 计算反射系数
    print("[Step 3] Calculating reflection coefficients...")
    rc = calculate_reflection_coefficients(impedance)
    
    # Step 4: 深度-时间转换
    print("[Step 4] Converting depth to two-way travel time...")
    twt = depth_to_time(layers)
    
    # Step 5: 创建反射系数序列
    print("[Step 5] Creating reflection coefficient series...")
    t, rc_series = create_rc_series(rc, twt, dt, total_time)
    
    # Step 6: 生成Ricker子波
    print("[Step 6] Generating Ricker wavelet...")
    t_wavelet, wavelet = ricker_wavelet(wavelet_freq, dt, wavelet_length)
    
    # Step 7: 褶积生成合成地震记录
    print("[Step 7] Generating synthetic seismogram by convolution...")
    seismogram = synthetic_seismogram(rc_series, wavelet)
    
    # Step 8: 添加噪声版本
    print("[Step 8] Creating noisy version (SNR=20dB)...")
    noisy_seismogram = add_noise(seismogram, snr_db=20)
    
    # 打印模型信息
    print_model_info(layers, impedance, rc, twt)
    
    # Step 9: 绘制结果
    print("\n[Step 9] Generating visualization plots...")
    
    # 主结果图
    plot_results(layers, impedance, rc, twt, t_wavelet, wavelet,
                 t, rc_series, seismogram, noisy_seismogram,
                 save_path='synthetic_seismogram_result.png')
    
    # 波形显示图
    plot_wiggle_traces(t, seismogram, n_traces=10, 
                       save_path='wiggle_display.png')
    
    # 验证图
    plot_verification(layers, t, seismogram, twt,
                      save_path='verification.png')
    
    print("\n" + "="*80)
    print("PROCESSING COMPLETE!")
    print("="*80)
    print("\nGenerated files:")
    print("  1. synthetic_seismogram_result.png - Complete analysis results")
    print("  2. wiggle_display.png - Multi-trace seismic section")
    print("  3. verification.png - Model-seismogram comparison")
    print("\n")
    
    return {
        'layers': layers,
        'impedance': impedance,
        'rc': rc,
        'twt': twt,
        'wavelet': wavelet,
        't': t,
        'rc_series': rc_series,
        'seismogram': seismogram,
        'noisy_seismogram': noisy_seismogram
    }


if __name__ == "__main__":
    results = main()
