#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成带有气泡脉动的合成地震数据用于测试

该模块生成模拟的浅水多通道地震数据，包含:
1. 震源子波（Ricker子波）
2. 气泡脉动信号
3. 反射层
4. 随机噪声
"""

import numpy as np
import matplotlib.pyplot as plt


def ricker_wavelet(freq, length, dt):
    """
    生成Ricker子波（墨西哥帽子波）
    
    参数:
        freq: 主频 (Hz)
        length: 长度（样本数）
        dt: 采样间隔 (s)
        
    返回:
        Ricker子波
    """
    t = np.arange(-length//2, length//2) * dt
    a = (np.pi * freq * t) ** 2
    wavelet = (1 - 2 * a) * np.exp(-a)
    return wavelet


def bubble_pulse(freq, amplitude_ratio, delay, length, dt):
    """
    生成气泡脉动信号
    
    气泡脉动是指气枪释放后，气泡在水压作用下的周期性振荡。
    在浅水环境中，气泡脉动更加显著，因为水压较小，气泡振荡周期更长。
    
    参数:
        freq: 气泡振荡频率 (Hz)
        amplitude_ratio: 相对于主脉冲的幅度比（通常0.3-0.7）
        delay: 相对于主脉冲的延迟时间 (ms)
        length: 长度（样本数）
        dt: 采样间隔 (s)
        
    返回:
        气泡脉动信号
    """
    t = np.arange(length) * dt
    # 气泡脉动是衰减的正弦振荡
    decay_rate = 2.0  # 衰减率
    bubble = amplitude_ratio * np.sin(2 * np.pi * freq * t) * np.exp(-decay_rate * t)
    
    # 添加延迟
    delay_samples = int(delay / 1000.0 / dt)
    if delay_samples > 0:
        bubble = np.concatenate([np.zeros(delay_samples), bubble[:-delay_samples]])
    
    return bubble


def generate_airgun_signature(freq_main=150, freq_bubble=25, bubble_ratio=0.5,
                               bubble_delay=30, length=200, dt=0.001):
    """
    生成包含气泡脉动的完整气枪震源签名
    
    参数:
        freq_main: 主脉冲频率 (Hz)
        freq_bubble: 气泡脉动频率 (Hz)
        bubble_ratio: 气泡脉动幅度比
        bubble_delay: 气泡脉动延迟 (ms)
        length: 长度（样本数）
        dt: 采样间隔 (s)
        
    返回:
        震源签名（主脉冲 + 气泡脉动）
    """
    # 主脉冲（Ricker子波）
    main_pulse = ricker_wavelet(freq_main, length, dt)
    
    # 气泡脉动
    bubble = bubble_pulse(freq_bubble, bubble_ratio, bubble_delay, length, dt)
    
    # 组合
    signature = main_pulse + bubble
    
    return signature, main_pulse, bubble


def generate_reflectivity_series(n_samples, n_reflectors=5, sparsity=0.98):
    """
    生成稀疏反射系数序列
    
    参数:
        n_samples: 样本数
        n_reflectors: 主要反射层数量
        sparsity: 稀疏度（0-1），越大越稀疏
        
    返回:
        反射系数序列
    """
    reflectivity = np.zeros(n_samples)
    
    # 主要反射层
    reflector_positions = np.random.randint(100, n_samples-100, n_reflectors)
    reflector_amplitudes = np.random.uniform(0.3, 1.0, n_reflectors)
    reflector_amplitudes *= np.random.choice([-1, 1], n_reflectors)
    
    reflectivity[reflector_positions] = reflector_amplitudes
    
    # 添加一些弱反射
    n_weak = int((1 - sparsity) * n_samples)
    weak_positions = np.random.randint(0, n_samples, n_weak)
    weak_amplitudes = np.random.uniform(-0.2, 0.2, n_weak)
    reflectivity[weak_positions] += weak_amplitudes
    
    return reflectivity


def generate_seismic_trace(source_signature, reflectivity, noise_level=0.05):
    """
    生成单道地震记录
    
    参数:
        source_signature: 震源签名
        reflectivity: 反射系数序列
        noise_level: 噪声水平
        
    返回:
        地震道
    """
    # 褶积生成地震道
    trace = np.convolve(source_signature, reflectivity, mode='same')
    
    # 添加随机噪声
    if noise_level > 0:
        noise = np.random.normal(0, noise_level * np.std(trace), len(trace))
        trace += noise
    
    return trace


def generate_multi_channel_data(n_traces=24, n_samples=1000, sampling_rate=1000,
                                freq_main=150, freq_bubble=25, bubble_ratio=0.5,
                                bubble_delay=30, noise_level=0.05):
    """
    生成多道地震数据
    
    参数:
        n_traces: 道数
        n_samples: 每道样本数
        sampling_rate: 采样率 (Hz)
        freq_main: 主频 (Hz)
        freq_bubble: 气泡频率 (Hz)
        bubble_ratio: 气泡幅度比
        bubble_delay: 气泡延迟 (ms)
        noise_level: 噪声水平
        
    返回:
        data: 多道地震数据 (n_samples, n_traces)
        signature: 震源签名
        clean_data: 无气泡脉动的干净数据
    """
    dt = 1.0 / sampling_rate
    
    # 生成震源签名
    signature, main_pulse, bubble = generate_airgun_signature(
        freq_main, freq_bubble, bubble_ratio, bubble_delay, 
        length=min(200, n_samples//2), dt=dt
    )
    
    # 初始化数据
    data = np.zeros((n_samples, n_traces))
    clean_data = np.zeros((n_samples, n_traces))
    
    for i in range(n_traces):
        # 生成反射系数序列（每道略有不同）
        reflectivity = generate_reflectivity_series(n_samples, 
                                                     n_reflectors=np.random.randint(4, 8))
        
        # 生成带气泡脉动的数据
        data[:, i] = generate_seismic_trace(signature, reflectivity, noise_level)
        
        # 生成无气泡脉动的干净数据（用于对比）
        clean_data[:, i] = generate_seismic_trace(main_pulse, reflectivity, noise_level)
    
    return data, signature, clean_data, main_pulse


def plot_synthetic_data(data, sampling_rate=1000, title="合成地震数据"):
    """
    绘制合成地震数据
    
    参数:
        data: 地震数据 (n_samples, n_traces)
        sampling_rate: 采样率
        title: 图标题
    """
    n_samples, n_traces = data.shape
    time = np.arange(n_samples) / sampling_rate * 1000  # 毫秒
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 8))
    
    # 道集显示
    ax = axes[0]
    trace_spacing = np.max(np.abs(data)) * 2
    for i in range(n_traces):
        trace = data[:, i]
        ax.plot(trace + i * trace_spacing, time, 'k-', linewidth=0.5)
        ax.fill_betweenx(time, i * trace_spacing, trace + i * trace_spacing, 
                         where=(trace > 0), color='black', alpha=0.6)
    
    ax.set_xlabel('道号')
    ax.set_ylabel('时间 (ms)')
    ax.set_title(f'{title} - 道集显示')
    ax.invert_yaxis()
    ax.set_xlim([-trace_spacing, n_traces * trace_spacing])
    
    # 密度图显示
    ax = axes[1]
    extent = [0, n_traces-1, time[-1], time[0]]
    im = ax.imshow(data, aspect='auto', cmap='seismic', extent=extent,
                   vmin=-np.percentile(np.abs(data), 95),
                   vmax=np.percentile(np.abs(data), 95))
    ax.set_xlabel('道号')
    ax.set_ylabel('时间 (ms)')
    ax.set_title(f'{title} - 密度图')
    plt.colorbar(im, ax=ax, label='振幅')
    
    plt.tight_layout()
    return fig


def save_test_data(filename, data, sampling_rate, metadata=None):
    """
    保存测试数据到NPZ格式
    
    参数:
        filename: 文件名
        data: 数据数组
        sampling_rate: 采样率
        metadata: 元数据字典
    """
    save_dict = {
        'data': data,
        'sampling_rate': sampling_rate
    }
    
    if metadata is not None:
        save_dict.update(metadata)
    
    np.savez(filename, **save_dict)
    print(f"数据已保存到: {filename}")


if __name__ == "__main__":
    print("生成测试数据...")
    print("=" * 60)
    
    # 生成参数
    n_traces = 24
    n_samples = 1000
    sampling_rate = 1000  # Hz
    freq_main = 150  # Hz - 主频
    freq_bubble = 25  # Hz - 气泡频率（浅水中典型值）
    bubble_ratio = 0.5  # 气泡幅度比
    bubble_delay = 30  # ms - 气泡延迟
    noise_level = 0.05
    
    print(f"参数设置:")
    print(f"  道数: {n_traces}")
    print(f"  样本数: {n_samples}")
    print(f"  采样率: {sampling_rate} Hz")
    print(f"  主频: {freq_main} Hz")
    print(f"  气泡频率: {freq_bubble} Hz")
    print(f"  气泡幅度比: {bubble_ratio}")
    print(f"  气泡延迟: {bubble_delay} ms")
    print(f"  噪声水平: {noise_level}")
    print("=" * 60)
    
    # 生成数据
    data, signature, clean_data, main_pulse = generate_multi_channel_data(
        n_traces, n_samples, sampling_rate,
        freq_main, freq_bubble, bubble_ratio, bubble_delay, noise_level
    )
    
    # 保存数据
    metadata = {
        'signature': signature,
        'clean_data': clean_data,
        'main_pulse': main_pulse,
        'freq_main': freq_main,
        'freq_bubble': freq_bubble,
        'bubble_ratio': bubble_ratio,
        'bubble_delay': bubble_delay
    }
    
    save_test_data('test_seismic_data.npz', data, sampling_rate, metadata)
    
    # 可视化
    print("\n生成可视化图像...")
    
    # 绘制震源签名
    dt = 1.0 / sampling_rate
    time_sig = np.arange(len(signature)) * dt * 1000
    
    fig1, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    axes[0, 0].plot(time_sig, main_pulse, 'b-', linewidth=1.5, label='主脉冲')
    axes[0, 0].set_xlabel('时间 (ms)')
    axes[0, 0].set_ylabel('振幅')
    axes[0, 0].set_title('气枪主脉冲（Ricker子波）')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()
    
    bubble_only = signature - main_pulse
    axes[0, 1].plot(time_sig, bubble_only, 'r-', linewidth=1.5, label='气泡脉动')
    axes[0, 1].set_xlabel('时间 (ms)')
    axes[0, 1].set_ylabel('振幅')
    axes[0, 1].set_title('气泡脉动信号')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()
    
    axes[1, 0].plot(time_sig, signature, 'g-', linewidth=1.5, label='完整签名')
    axes[1, 0].set_xlabel('时间 (ms)')
    axes[1, 0].set_ylabel('振幅')
    axes[1, 0].set_title('完整震源签名（主脉冲 + 气泡脉动）')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()
    
    # 频谱
    from scipy.fft import fft, fftfreq
    spectrum = np.abs(fft(signature))
    freqs = fftfreq(len(signature), dt)
    positive_freq_idx = freqs >= 0
    
    axes[1, 1].plot(freqs[positive_freq_idx], spectrum[positive_freq_idx], 'purple', linewidth=1.5)
    axes[1, 1].set_xlabel('频率 (Hz)')
    axes[1, 1].set_ylabel('振幅谱')
    axes[1, 1].set_title('震源签名频谱')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].set_xlim([0, 300])
    
    plt.tight_layout()
    plt.savefig('source_signature.png', dpi=150)
    print("震源签名图已保存: source_signature.png")
    
    # 绘制地震数据
    fig2 = plot_synthetic_data(data, sampling_rate, "带气泡脉动的合成地震数据")
    plt.savefig('synthetic_seismic_data.png', dpi=150)
    print("合成地震数据图已保存: synthetic_seismic_data.png")
    
    # 绘制对比（有气泡 vs 无气泡）
    fig3, axes = plt.subplots(1, 3, figsize=(18, 8))
    
    trace_idx = n_traces // 2
    time = np.arange(n_samples) / sampling_rate * 1000
    
    axes[0].plot(time, clean_data[:, trace_idx], 'b-', linewidth=0.8)
    axes[0].set_xlabel('时间 (ms)')
    axes[0].set_ylabel('振幅')
    axes[0].set_title('无气泡脉动数据（理想）')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(time, data[:, trace_idx], 'r-', linewidth=0.8)
    axes[1].set_xlabel('时间 (ms)')
    axes[1].set_ylabel('振幅')
    axes[1].set_title('带气泡脉动数据（实际）')
    axes[1].grid(True, alpha=0.3)
    
    axes[2].plot(time, data[:, trace_idx] - clean_data[:, trace_idx], 'g-', linewidth=0.8)
    axes[2].set_xlabel('时间 (ms)')
    axes[2].set_ylabel('振幅')
    axes[2].set_title('气泡脉动成分')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('data_comparison.png', dpi=150)
    print("数据对比图已保存: data_comparison.png")
    
    print("\n" + "=" * 60)
    print("测试数据生成完成！")
    print("=" * 60)
