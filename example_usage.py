#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
气泡脉动压制程序使用示例

本文件展示如何使用气泡脉动压制程序处理实际地震数据
"""

import numpy as np
import matplotlib.pyplot as plt
from airgun_bubble_suppression import AirgunBubbleSuppressor, plot_comparison


def example1_basic_usage():
    """
    示例1: 基本使用 - 处理单道数据
    """
    print("\n" + "="*60)
    print("示例1: 基本使用 - 预测反褶积")
    print("="*60)
    
    # 加载测试数据
    data_file = np.load('test_seismic_data.npz')
    data = data_file['data']
    sampling_rate = data_file['sampling_rate']
    
    print(f"数据尺寸: {data.shape}")
    print(f"采样率: {sampling_rate} Hz")
    
    # 创建处理器
    suppressor = AirgunBubbleSuppressor(sampling_rate)
    
    # 应用预测反褶积
    # 假设水深30m，气泡周期约150ms，预测步长75样本
    processed = suppressor.predictive_deconvolution(
        data,
        prediction_lag=75,
        operator_length=200,
        white_noise=0.01
    )
    
    print("处理完成!")
    
    # 评估效果
    metrics = suppressor.quality_metrics(data, processed)
    print(f"\n处理效果:")
    print(f"  SNR改善: {metrics['snr_improvement_db']:.2f} dB")
    print(f"  相关系数: {metrics['correlation']:.4f}")
    
    # 可视化
    plot_comparison(data, processed, sampling_rate, trace_idx=0)
    plt.savefig('example1_result.png', dpi=150)
    print("结果已保存: example1_result.png")


def example2_with_signature():
    """
    示例2: 使用已知震源签名的签名反褶积
    """
    print("\n" + "="*60)
    print("示例2: 签名反褶积")
    print("="*60)
    
    # 加载数据
    data_file = np.load('test_seismic_data.npz')
    data = data_file['data']
    signature = data_file['signature']  # 震源签名
    sampling_rate = data_file['sampling_rate']
    
    print(f"震源签名长度: {len(signature)} 样本")
    
    # 创建处理器
    suppressor = AirgunBubbleSuppressor(sampling_rate)
    
    # 应用签名反褶积
    processed = suppressor.signature_deconvolution(
        data,
        signature,
        white_noise=0.01
    )
    
    print("签名反褶积完成!")
    
    # 评估
    metrics = suppressor.quality_metrics(data, processed)
    print(f"\n处理效果:")
    print(f"  SNR改善: {metrics['snr_improvement_db']:.2f} dB")
    print(f"  相关系数: {metrics['correlation']:.4f}")
    
    # 保存
    plot_comparison(data, processed, sampling_rate, trace_idx=5)
    plt.savefig('example2_result.png', dpi=150)
    print("结果已保存: example2_result.png")


def example3_combined_approach():
    """
    示例3: 组合方法 - 预测反褶积 + 带通滤波
    """
    print("\n" + "="*60)
    print("示例3: 组合方法")
    print("="*60)
    
    # 加载数据
    data_file = np.load('test_seismic_data.npz')
    data = data_file['data']
    sampling_rate = data_file['sampling_rate']
    bubble_freq = data_file['freq_bubble']
    
    print(f"气泡频率: {bubble_freq} Hz")
    
    # 创建处理器
    suppressor = AirgunBubbleSuppressor(sampling_rate)
    
    # 步骤1: 预处理带通滤波
    print("步骤1: 预处理带通滤波...")
    temp1 = suppressor.bandpass_filter(
        data,
        lowcut=50,
        highcut=400,
        order=4
    )
    
    # 步骤2: 预测反褶积
    print("步骤2: 预测反褶积...")
    prediction_lag = int(0.5 / bubble_freq * sampling_rate)
    temp2 = suppressor.predictive_deconvolution(
        temp1,
        prediction_lag=prediction_lag,
        operator_length=200,
        white_noise=0.01
    )
    
    # 步骤3: 后处理带通滤波
    print("步骤3: 后处理带通滤波...")
    processed = suppressor.bandpass_filter(
        temp2,
        lowcut=60,
        highcut=350,
        order=4
    )
    
    print("组合处理完成!")
    
    # 评估
    metrics = suppressor.quality_metrics(data, processed)
    print(f"\n处理效果:")
    print(f"  SNR改善: {metrics['snr_improvement_db']:.2f} dB")
    print(f"  相关系数: {metrics['correlation']:.4f}")
    print(f"  能量保持: {metrics['energy_ratio']:.4f}")
    
    # 可视化对比
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    time = np.arange(data.shape[0]) / sampling_rate * 1000
    trace_idx = 6
    
    axes[0, 0].plot(time, data[:, trace_idx], 'b-', linewidth=0.8)
    axes[0, 0].set_title('原始数据')
    axes[0, 0].set_xlabel('时间 (ms)')
    axes[0, 0].set_ylabel('振幅')
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].plot(time, temp1[:, trace_idx], 'g-', linewidth=0.8)
    axes[0, 1].set_title('步骤1: 预处理带通滤波')
    axes[0, 1].set_xlabel('时间 (ms)')
    axes[0, 1].set_ylabel('振幅')
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].plot(time, temp2[:, trace_idx], 'orange', linewidth=0.8)
    axes[1, 0].set_title('步骤2: 预测反褶积')
    axes[1, 0].set_xlabel('时间 (ms)')
    axes[1, 0].set_ylabel('振幅')
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].plot(time, processed[:, trace_idx], 'r-', linewidth=0.8)
    axes[1, 1].set_title('步骤3: 最终结果')
    axes[1, 1].set_xlabel('时间 (ms)')
    axes[1, 1].set_ylabel('振幅')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('example3_result.png', dpi=150)
    print("结果已保存: example3_result.png")


def example4_frequency_analysis():
    """
    示例4: 频率分析和陷波滤波
    """
    print("\n" + "="*60)
    print("示例4: 频率分析和陷波滤波")
    print("="*60)
    
    # 加载数据
    data_file = np.load('test_seismic_data.npz')
    data = data_file['data']
    sampling_rate = data_file['sampling_rate']
    bubble_freq = data_file['freq_bubble']
    
    # 创建处理器
    suppressor = AirgunBubbleSuppressor(sampling_rate)
    
    # 分析频谱
    print("分析原始数据频谱...")
    freqs, amp = suppressor.compute_spectrum(data)
    
    # 找峰值
    from scipy.signal import find_peaks
    peaks, _ = find_peaks(amp, height=np.max(amp)*0.1)
    print(f"检测到的频谱峰值: {freqs[peaks]} Hz")
    
    # 应用陷波滤波
    print(f"\n在气泡频率 {bubble_freq} Hz 应用陷波滤波...")
    processed = suppressor.notch_filter(
        data,
        bubble_freq=bubble_freq,
        Q=30
    )
    
    # 分析处理后频谱
    freqs_proc, amp_proc = suppressor.compute_spectrum(processed)
    
    # 可视化
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 时域对比
    time = np.arange(data.shape[0]) / sampling_rate * 1000
    trace_idx = 8
    
    axes[0, 0].plot(time, data[:, trace_idx], 'b-', linewidth=0.8)
    axes[0, 0].set_title('原始数据（时域）')
    axes[0, 0].set_xlabel('时间 (ms)')
    axes[0, 0].set_ylabel('振幅')
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].plot(time, processed[:, trace_idx], 'r-', linewidth=0.8)
    axes[0, 1].set_title('陷波滤波后（时域）')
    axes[0, 1].set_xlabel('时间 (ms)')
    axes[0, 1].set_ylabel('振幅')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 频域对比
    axes[1, 0].plot(freqs, amp, 'b-', linewidth=1.0)
    axes[1, 0].axvline(bubble_freq, color='r', linestyle='--', 
                       label=f'气泡频率 {bubble_freq}Hz')
    axes[1, 0].set_title('原始数据频谱')
    axes[1, 0].set_xlabel('频率 (Hz)')
    axes[1, 0].set_ylabel('振幅谱')
    axes[1, 0].set_xlim([0, 200])
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()
    
    axes[1, 1].plot(freqs_proc, amp_proc, 'r-', linewidth=1.0)
    axes[1, 1].axvline(bubble_freq, color='g', linestyle='--', 
                       label=f'陷波位置 {bubble_freq}Hz')
    axes[1, 1].set_title('陷波滤波后频谱')
    axes[1, 1].set_xlabel('频率 (Hz)')
    axes[1, 1].set_ylabel('振幅谱')
    axes[1, 1].set_xlim([0, 200])
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.savefig('example4_result.png', dpi=150)
    print("结果已保存: example4_result.png")
    
    # 打印频谱在气泡频率处的衰减
    idx = np.argmin(np.abs(freqs - bubble_freq))
    attenuation = 20 * np.log10(amp_proc[idx] / amp[idx])
    print(f"\n在 {bubble_freq} Hz 处的衰减: {attenuation:.2f} dB")


def example5_batch_processing():
    """
    示例5: 批量处理多个文件
    """
    print("\n" + "="*60)
    print("示例5: 批量处理")
    print("="*60)
    
    # 假设有多个数据文件
    input_files = ['test_seismic_data.npz']  # 实际应用中可能有多个文件
    
    # 处理参数
    params = {
        'sampling_rate': 1000,
        'prediction_lag': 75,
        'operator_length': 200,
        'white_noise': 0.01,
        'bandpass_low': 50,
        'bandpass_high': 350
    }
    
    for i, file_path in enumerate(input_files):
        print(f"\n处理文件 {i+1}/{len(input_files)}: {file_path}")
        
        # 加载数据
        data_file = np.load(file_path)
        data = data_file['data']
        
        # 创建处理器
        suppressor = AirgunBubbleSuppressor(params['sampling_rate'])
        
        # 组合处理
        print("  应用预测反褶积...")
        temp = suppressor.predictive_deconvolution(
            data,
            prediction_lag=params['prediction_lag'],
            operator_length=params['operator_length'],
            white_noise=params['white_noise']
        )
        
        print("  应用带通滤波...")
        processed = suppressor.bandpass_filter(
            temp,
            lowcut=params['bandpass_low'],
            highcut=params['bandpass_high'],
            order=4
        )
        
        # 保存结果
        output_file = file_path.replace('.npz', '_processed.npz')
        np.savez(output_file, 
                 data=processed,
                 sampling_rate=params['sampling_rate'],
                 processing_params=params)
        
        print(f"  结果已保存: {output_file}")
        
        # 评估
        metrics = suppressor.quality_metrics(data, processed)
        print(f"  SNR改善: {metrics['snr_improvement_db']:.2f} dB")
    
    print("\n批量处理完成!")


def example6_parameter_tuning():
    """
    示例6: 参数调优 - 对比不同参数的效果
    """
    print("\n" + "="*60)
    print("示例6: 参数调优")
    print("="*60)
    
    # 加载数据
    data_file = np.load('test_seismic_data.npz')
    data = data_file['data']
    sampling_rate = data_file['sampling_rate']
    
    # 创建处理器
    suppressor = AirgunBubbleSuppressor(sampling_rate)
    
    # 测试不同的预测步长
    prediction_lags = [50, 75, 100, 125]
    
    print("测试不同预测步长的效果:")
    print(f"{'预测步长':<12} {'SNR改善(dB)':<15} {'相关系数':<12}")
    print("-" * 45)
    
    results = {}
    for lag in prediction_lags:
        processed = suppressor.predictive_deconvolution(
            data.copy(),
            prediction_lag=lag,
            operator_length=200,
            white_noise=0.01
        )
        
        metrics = suppressor.quality_metrics(data, processed)
        results[lag] = (processed, metrics)
        
        print(f"{lag:<12} {metrics['snr_improvement_db']:<15.2f} "
              f"{metrics['correlation']:<12.4f}")
    
    # 找最佳参数
    best_lag = max(results.keys(), 
                   key=lambda k: results[k][1]['snr_improvement_db'])
    print(f"\n最佳预测步长: {best_lag} 样本")
    
    # 可视化对比
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    time = np.arange(data.shape[0]) / sampling_rate * 1000
    trace_idx = 5
    
    for idx, lag in enumerate(prediction_lags):
        row = idx // 2
        col = idx % 2
        ax = axes[row, col]
        
        processed, metrics = results[lag]
        ax.plot(time, processed[:, trace_idx], linewidth=0.8)
        ax.set_title(f'预测步长={lag}, SNR={metrics["snr_improvement_db"]:.1f}dB')
        ax.set_xlabel('时间 (ms)')
        ax.set_ylabel('振幅')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('example6_result.png', dpi=150)
    print("参数对比图已保存: example6_result.png")


if __name__ == "__main__":
    print("\n" + "="*60)
    print("气泡脉动压制程序 - 使用示例")
    print("="*60)
    
    # 首先生成测试数据（如果不存在）
    import os
    if not os.path.exists('test_seismic_data.npz'):
        print("\n未找到测试数据，正在生成...")
        from generate_test_data import generate_multi_channel_data, save_test_data
        
        data, signature, clean_data, main_pulse = generate_multi_channel_data(
            n_traces=24,
            n_samples=1000,
            sampling_rate=1000,
            freq_main=150,
            freq_bubble=25,
            bubble_ratio=0.5,
            bubble_delay=30,
            noise_level=0.05
        )
        
        metadata = {
            'signature': signature,
            'clean_data': clean_data,
            'main_pulse': main_pulse,
            'freq_main': 150,
            'freq_bubble': 25,
            'bubble_ratio': 0.5,
            'bubble_delay': 30
        }
        
        save_test_data('test_seismic_data.npz', data, 1000, metadata)
        print("测试数据生成完成!\n")
    
    # 运行示例
    print("\n选择要运行的示例:")
    print("1. 基本使用 - 预测反褶积")
    print("2. 签名反褶积")
    print("3. 组合方法")
    print("4. 频率分析和陷波滤波")
    print("5. 批量处理")
    print("6. 参数调优")
    print("7. 运行所有示例")
    
    choice = input("\n请输入选项 (1-7): ").strip()
    
    if choice == '1':
        example1_basic_usage()
    elif choice == '2':
        example2_with_signature()
    elif choice == '3':
        example3_combined_approach()
    elif choice == '4':
        example4_frequency_analysis()
    elif choice == '5':
        example5_batch_processing()
    elif choice == '6':
        example6_parameter_tuning()
    elif choice == '7':
        example1_basic_usage()
        example2_with_signature()
        example3_combined_approach()
        example4_frequency_analysis()
        example5_batch_processing()
        example6_parameter_tuning()
    else:
        print("无效选项，运行示例1")
        example1_basic_usage()
    
    print("\n" + "="*60)
    print("示例运行完成!")
    print("="*60)
