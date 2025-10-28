#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
气泡脉动压制测试脚本

该脚本演示如何使用不同的方法压制气泡脉动，并对比效果
"""

import numpy as np
import matplotlib.pyplot as plt
from airgun_bubble_suppression import AirgunBubbleSuppressor, plot_comparison
from generate_test_data import generate_multi_channel_data
import warnings
warnings.filterwarnings('ignore')


def test_all_methods():
    """
    测试所有气泡脉动压制方法
    """
    print("=" * 80)
    print("气泡脉动压制方法对比测试")
    print("=" * 80)
    
    # 生成测试数据
    print("\n1. 生成测试数据...")
    n_traces = 12
    n_samples = 1000
    sampling_rate = 1000  # Hz
    freq_main = 150  # Hz
    freq_bubble = 25  # Hz - 浅水气泡脉动典型频率
    bubble_ratio = 0.6  # 气泡幅度比
    bubble_delay = 30  # ms
    noise_level = 0.03
    
    data, signature, clean_data, main_pulse = generate_multi_channel_data(
        n_traces, n_samples, sampling_rate,
        freq_main, freq_bubble, bubble_ratio, bubble_delay, noise_level
    )
    
    print(f"   数据尺寸: {data.shape}")
    print(f"   采样率: {sampling_rate} Hz")
    print(f"   气泡频率: {freq_bubble} Hz")
    
    # 初始化处理器
    suppressor = AirgunBubbleSuppressor(sampling_rate)
    
    # 存储所有处理结果
    results = {}
    
    # 方法1: 预测反褶积
    print("\n2. 应用预测反褶积...")
    # 预测步长设置为气泡周期的一半
    prediction_lag = int(0.5 / freq_bubble * sampling_rate)
    print(f"   预测步长: {prediction_lag} 样本")
    
    results['predictive_decon'] = suppressor.predictive_deconvolution(
        data.copy(), 
        prediction_lag=prediction_lag,
        operator_length=60,
        white_noise=0.01
    )
    
    # 方法2: 签名反褶积
    print("\n3. 应用签名反褶积...")
    results['signature_decon'] = suppressor.signature_deconvolution(
        data.copy(),
        signature,
        white_noise=0.01
    )
    
    # 方法3: 陷波滤波
    print("\n4. 应用陷波滤波...")
    results['notch_filter'] = suppressor.notch_filter(
        data.copy(),
        bubble_freq=freq_bubble,
        Q=30
    )
    
    # 方法4: 频谱白化
    print("\n5. 应用频谱白化...")
    results['spectral_whitening'] = suppressor.spectral_whitening(
        data.copy(),
        freq_range=[10, 400],
        smooth_window=5
    )
    
    # 方法5: 自适应维纳滤波
    print("\n6. 应用自适应维纳滤波...")
    results['adaptive_wiener'] = suppressor.adaptive_wiener_filter(
        data.copy(),
        noise_estimate_window=100,
        filter_length=40
    )
    
    # 方法6: 带通滤波
    print("\n7. 应用带通滤波...")
    results['bandpass'] = suppressor.bandpass_filter(
        data.copy(),
        lowcut=50,
        highcut=350,
        order=4
    )
    
    # 方法7: 组合方法（预测反褶积 + 带通滤波）
    print("\n8. 应用组合方法...")
    temp = suppressor.predictive_deconvolution(
        data.copy(),
        prediction_lag=prediction_lag,
        operator_length=60,
        white_noise=0.01
    )
    results['combined'] = suppressor.bandpass_filter(
        temp,
        lowcut=50,
        highcut=350,
        order=4
    )
    
    # 评估所有方法
    print("\n" + "=" * 80)
    print("处理效果评估")
    print("=" * 80)
    print(f"{'方法':<25} {'SNR改善(dB)':<15} {'相关系数':<12} {'能量比':<10}")
    print("-" * 80)
    
    metrics_summary = {}
    for method_name, processed_data in results.items():
        metrics = suppressor.quality_metrics(data, processed_data)
        metrics_summary[method_name] = metrics
        
        method_display = {
            'predictive_decon': '预测反褶积',
            'signature_decon': '签名反褶积',
            'notch_filter': '陷波滤波',
            'spectral_whitening': '频谱白化',
            'adaptive_wiener': '自适应维纳滤波',
            'bandpass': '带通滤波',
            'combined': '组合方法'
        }
        
        print(f"{method_display[method_name]:<25} "
              f"{metrics['snr_improvement_db']:<15.2f} "
              f"{metrics['correlation']:<12.4f} "
              f"{metrics['energy_ratio']:<10.4f}")
    
    # 可视化对比
    print("\n9. 生成对比图...")
    
    # 选择一道数据进行详细对比
    trace_idx = n_traces // 2
    
    # 创建综合对比图
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(4, 3, hspace=0.3, wspace=0.3)
    
    time = np.arange(n_samples) / sampling_rate * 1000
    
    # 原始数据
    ax0 = fig.add_subplot(gs[0, :])
    ax0.plot(time, data[:, trace_idx], 'b-', linewidth=0.8, label='原始数据（含气泡脉动）')
    ax0.plot(time, clean_data[:, trace_idx], 'g--', linewidth=0.8, alpha=0.7, label='理想数据（无气泡）')
    ax0.set_xlabel('时间 (ms)')
    ax0.set_ylabel('振幅')
    ax0.set_title('原始数据对比')
    ax0.legend()
    ax0.grid(True, alpha=0.3)
    
    # 各种方法的处理结果
    method_list = [
        ('predictive_decon', '预测反褶积'),
        ('signature_decon', '签名反褶积'),
        ('notch_filter', '陷波滤波'),
        ('spectral_whitening', '频谱白化'),
        ('adaptive_wiener', '自适应维纳滤波'),
        ('bandpass', '带通滤波'),
        ('combined', '组合方法')
    ]
    
    for idx, (method_key, method_name) in enumerate(method_list):
        row = 1 + idx // 3
        col = idx % 3
        ax = fig.add_subplot(gs[row, col])
        
        processed = results[method_key][:, trace_idx]
        ax.plot(time, processed, 'r-', linewidth=0.8, label='处理后')
        ax.plot(time, clean_data[:, trace_idx], 'g--', linewidth=0.6, alpha=0.5, label='理想')
        
        metrics = metrics_summary[method_key]
        title = f"{method_name}\nSNR: {metrics['snr_improvement_db']:.1f}dB, " \
                f"相关: {metrics['correlation']:.3f}"
        ax.set_title(title, fontsize=9)
        ax.set_xlabel('时间 (ms)', fontsize=8)
        ax.set_ylabel('振幅', fontsize=8)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
    
    plt.savefig('method_comparison.png', dpi=150, bbox_inches='tight')
    print("   方法对比图已保存: method_comparison.png")
    
    # 频谱对比
    fig2, axes = plt.subplots(3, 3, figsize=(16, 12))
    axes = axes.flatten()
    
    # 原始数据频谱
    freqs_orig, amp_orig = suppressor.compute_spectrum(data)
    axes[0].plot(freqs_orig, amp_orig, 'b-', linewidth=1.0)
    axes[0].set_title('原始数据频谱')
    axes[0].set_xlabel('频率 (Hz)')
    axes[0].set_ylabel('振幅谱')
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim([0, 400])
    axes[0].axvline(freq_bubble, color='r', linestyle='--', alpha=0.5, label=f'气泡频率 {freq_bubble}Hz')
    axes[0].legend(fontsize=8)
    
    # 理想数据频谱
    freqs_clean, amp_clean = suppressor.compute_spectrum(clean_data)
    axes[1].plot(freqs_clean, amp_clean, 'g-', linewidth=1.0)
    axes[1].set_title('理想数据频谱（无气泡）')
    axes[1].set_xlabel('频率 (Hz)')
    axes[1].set_ylabel('振幅谱')
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xlim([0, 400])
    
    # 各方法处理后的频谱
    for idx, (method_key, method_name) in enumerate(method_list):
        ax_idx = idx + 2
        if ax_idx < len(axes):
            freqs, amp = suppressor.compute_spectrum(results[method_key])
            axes[ax_idx].plot(freqs, amp, 'r-', linewidth=1.0, label='处理后')
            axes[ax_idx].plot(freqs_clean, amp_clean, 'g--', linewidth=0.6, alpha=0.5, label='理想')
            axes[ax_idx].set_title(method_name)
            axes[ax_idx].set_xlabel('频率 (Hz)')
            axes[ax_idx].set_ylabel('振幅谱')
            axes[ax_idx].grid(True, alpha=0.3)
            axes[ax_idx].set_xlim([0, 400])
            axes[ax_idx].legend(fontsize=7)
    
    plt.tight_layout()
    plt.savefig('spectrum_comparison.png', dpi=150, bbox_inches='tight')
    print("   频谱对比图已保存: spectrum_comparison.png")
    
    # 推荐最佳方法
    print("\n" + "=" * 80)
    print("处理建议")
    print("=" * 80)
    
    # 找出SNR改善最好的方法
    best_method = max(metrics_summary.items(), 
                     key=lambda x: x[1]['snr_improvement_db'])
    
    method_display = {
        'predictive_decon': '预测反褶积',
        'signature_decon': '签名反褶积',
        'notch_filter': '陷波滤波',
        'spectral_whitening': '频谱白化',
        'adaptive_wiener': '自适应维纳滤波',
        'bandpass': '带通滤波',
        'combined': '组合方法'
    }
    
    print(f"\n最佳方法: {method_display[best_method[0]]}")
    print(f"  - SNR改善: {best_method[1]['snr_improvement_db']:.2f} dB")
    print(f"  - 相关系数: {best_method[1]['correlation']:.4f}")
    print(f"  - 能量保持: {best_method[1]['energy_ratio']:.4f}")
    
    print("\n针对浅水多通道超高分辨率地震数据的处理建议:")
    print("  1. 预测反褶积: 适用于气泡脉动周期稳定的情况")
    print("  2. 签名反褶积: 需要准确的震源签名，效果最直接")
    print("  3. 组合方法: 预测反褶积 + 带通滤波，综合效果好")
    print("  4. 陷波滤波: 适用于气泡频率单一且已知的情况")
    print("  5. 频谱白化: 可提高分辨率，但可能损失振幅信息")
    
    print("\n参数调整建议:")
    print(f"  - 预测步长应设为气泡周期的1/2: {prediction_lag} 样本")
    print(f"  - 气泡频率 {freq_bubble} Hz 应在陷波滤波中精确设置")
    print(f"  - 带通滤波保留频带: 50-350 Hz（根据目标层深度调整）")
    
    print("\n" + "=" * 80)
    print("测试完成！")
    print("=" * 80)
    
    return data, clean_data, results, metrics_summary


if __name__ == "__main__":
    # 运行测试
    data, clean_data, results, metrics = test_all_methods()
    
    # 显示图形（如果在交互模式下）
    # plt.show()
