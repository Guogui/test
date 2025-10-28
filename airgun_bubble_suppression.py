#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
气枪震源浅水多通道超高分辨率地震数据气泡脉动压制程序

作者: Seismic Processing Team
日期: 2025-10-28

主要功能:
1. 预测反褶积 (Predictive Deconvolution)
2. 签名反褶积 (Signature Deconvolution)
3. 匹配滤波 (Matched Filtering)
4. 维纳滤波 (Wiener Filtering)
5. 频率域处理
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.fft import fft, ifft, fftfreq
from scipy.linalg import toeplitz
import warnings
warnings.filterwarnings('ignore')


class AirgunBubbleSuppressor:
    """
    气枪气泡脉动压制主类
    
    该类实现了多种气泡脉动压制方法，适用于浅水多通道超高分辨率地震数据
    """
    
    def __init__(self, sampling_rate=1000.0):
        """
        初始化
        
        参数:
            sampling_rate: 采样率 (Hz)，默认1000 Hz
        """
        self.sampling_rate = sampling_rate
        self.dt = 1.0 / sampling_rate  # 采样间隔
        
    def predictive_deconvolution(self, data, prediction_lag=20, operator_length=40, 
                                  white_noise=0.01):
        """
        预测反褶积 - 压制周期性成分（气泡脉动）
        
        原理:
        预测反褶积通过设计一个预测滤波器来预测并消除周期性的气泡脉动信号。
        该方法假设气泡脉动是可预测的周期性成分，而反射信号是随机的。
        
        参数:
            data: 输入地震数据 (n_samples, n_traces)
            prediction_lag: 预测步长（样本数），应设置为气泡周期的一半
            operator_length: 反褶积算子长度
            white_noise: 白噪声水平（稳定因子），防止除零
            
        返回:
            处理后的数据
        """
        if data.ndim == 1:
            data = data.reshape(-1, 1)
            
        n_samples, n_traces = data.shape
        output = np.zeros_like(data)
        
        for trace_idx in range(n_traces):
            trace = data[:, trace_idx]
            
            # 计算自相关
            autocorr = np.correlate(trace, trace, mode='full')
            autocorr = autocorr[len(autocorr)//2:]
            autocorr = autocorr[:operator_length]
            
            # 构建Toeplitz矩阵
            R = toeplitz(autocorr)
            
            # 添加白噪声稳定
            R += white_noise * np.max(np.abs(autocorr)) * np.eye(operator_length)
            
            # 构建右侧向量（延迟的自相关）
            if prediction_lag < len(autocorr):
                r = autocorr[prediction_lag]
            else:
                r = 0.0
                
            # 求解维纳-霍普夫方程
            try:
                # 预测滤波器
                prediction_filter = np.zeros(operator_length)
                prediction_filter[0] = 1.0
                
                if prediction_lag > 0 and prediction_lag < operator_length:
                    r_vec = np.zeros(operator_length)
                    r_vec[prediction_lag] = 1.0
                    prediction_filter = np.linalg.solve(R, autocorr * r_vec[0])
                
                # 应用预测滤波器
                output[:, trace_idx] = signal.convolve(trace, prediction_filter, mode='same')
                
            except np.linalg.LinAlgError:
                # 如果求解失败，返回原始数据
                output[:, trace_idx] = trace
                
        return output
    
    def signature_deconvolution(self, data, source_signature, white_noise=0.01):
        """
        签名反褶积 - 使用已知震源子波进行反褶积
        
        原理:
        当已知震源签名（包括气泡脉动）时，可以通过反褶积将其从数据中移除。
        该方法使用维纳滤波设计反褶积算子。
        
        参数:
            data: 输入地震数据
            source_signature: 震源签名（包括气泡脉动）
            white_noise: 白噪声水平
            
        返回:
            处理后的数据
        """
        if data.ndim == 1:
            data = data.reshape(-1, 1)
            
        n_samples, n_traces = data.shape
        output = np.zeros_like(data)
        
        # 计算震源签名的自相关
        sig_autocorr = np.correlate(source_signature, source_signature, mode='full')
        sig_autocorr = sig_autocorr[len(sig_autocorr)//2:]
        
        # 设计维纳反褶积滤波器
        filter_length = min(len(source_signature), 100)
        sig_autocorr = sig_autocorr[:filter_length]
        
        R = toeplitz(sig_autocorr)
        R += white_noise * np.max(np.abs(sig_autocorr)) * np.eye(filter_length)
        
        # 期望输出是单位脉冲
        d = np.zeros(filter_length)
        d[0] = sig_autocorr[0]
        
        try:
            wiener_filter = np.linalg.solve(R, d)
            
            # 应用滤波器到每道数据
            for trace_idx in range(n_traces):
                output[:, trace_idx] = signal.convolve(data[:, trace_idx], 
                                                       wiener_filter, mode='same')
        except np.linalg.LinAlgError:
            output = data.copy()
            
        return output
    
    def notch_filter(self, data, bubble_freq, Q=30):
        """
        陷波滤波器 - 压制特定频率的气泡脉动
        
        原理:
        如果气泡脉动的主频已知，可以使用陷波滤波器压制该频率成分。
        
        参数:
            data: 输入数据
            bubble_freq: 气泡脉动频率 (Hz)
            Q: 品质因子，控制陷波宽度
            
        返回:
            处理后的数据
        """
        if data.ndim == 1:
            data = data.reshape(-1, 1)
            
        n_samples, n_traces = data.shape
        output = np.zeros_like(data)
        
        # 归一化频率
        w0 = bubble_freq / (self.sampling_rate / 2)
        
        # 设计陷波滤波器
        b, a = signal.iirnotch(w0, Q)
        
        # 应用滤波器
        for trace_idx in range(n_traces):
            output[:, trace_idx] = signal.filtfilt(b, a, data[:, trace_idx])
            
        return output
    
    def matched_filter(self, data, bubble_wavelet):
        """
        匹配滤波 - 检测并压制气泡脉动
        
        原理:
        使用已知的气泡脉动波形作为模板，通过匹配滤波检测其位置，
        然后从数据中减去缩放后的气泡波形。
        
        参数:
            data: 输入数据
            bubble_wavelet: 气泡脉动波形
            
        返回:
            处理后的数据
        """
        if data.ndim == 1:
            data = data.reshape(-1, 1)
            
        n_samples, n_traces = data.shape
        output = data.copy()
        
        for trace_idx in range(n_traces):
            trace = data[:, trace_idx]
            
            # 匹配滤波检测气泡位置
            correlation = signal.correlate(trace, bubble_wavelet, mode='same')
            
            # 归一化相关
            bubble_energy = np.sum(bubble_wavelet ** 2)
            if bubble_energy > 0:
                correlation = correlation / bubble_energy
                
            # 找到强相关位置并减去气泡波形
            threshold = 0.3 * np.max(np.abs(correlation))
            bubble_positions = np.where(np.abs(correlation) > threshold)[0]
            
            for pos in bubble_positions:
                start = max(0, pos - len(bubble_wavelet)//2)
                end = min(n_samples, pos + len(bubble_wavelet)//2 + 1)
                wavelet_start = max(0, len(bubble_wavelet)//2 - pos)
                wavelet_end = wavelet_start + (end - start)
                
                if wavelet_end <= len(bubble_wavelet):
                    # 缩放并减去气泡波形
                    scale = correlation[pos]
                    output[start:end, trace_idx] -= scale * bubble_wavelet[wavelet_start:wavelet_end]
                    
        return output
    
    def spectral_whitening(self, data, freq_range=None, smooth_window=5):
        """
        频谱白化 - 均衡频谱以压制周期性气泡能量
        
        原理:
        通过频谱白化，可以压制气泡脉动引起的频谱不均匀性，
        提高地震数据的分辨率。
        
        参数:
            data: 输入数据
            freq_range: 处理频率范围 [f_min, f_max] (Hz)
            smooth_window: 频谱平滑窗口长度
            
        返回:
            处理后的数据
        """
        if data.ndim == 1:
            data = data.reshape(-1, 1)
            
        n_samples, n_traces = data.shape
        output = np.zeros_like(data)
        
        for trace_idx in range(n_traces):
            trace = data[:, trace_idx]
            
            # FFT
            spectrum = fft(trace)
            freqs = fftfreq(n_samples, self.dt)
            
            # 计算振幅谱
            amplitude = np.abs(spectrum)
            phase = np.angle(spectrum)
            
            # 平滑振幅谱
            if smooth_window > 1:
                amplitude_smooth = np.convolve(amplitude, 
                                              np.ones(smooth_window)/smooth_window, 
                                              mode='same')
            else:
                amplitude_smooth = amplitude
                
            # 白化
            amplitude_smooth[amplitude_smooth < 1e-10] = 1e-10
            whitened_spectrum = spectrum / amplitude_smooth
            
            # 频率范围限制
            if freq_range is not None:
                mask = (np.abs(freqs) < freq_range[0]) | (np.abs(freqs) > freq_range[1])
                whitened_spectrum[mask] = 0
                
            # IFFT
            output[:, trace_idx] = np.real(ifft(whitened_spectrum))
            
        return output
    
    def adaptive_wiener_filter(self, data, noise_estimate_window=100, filter_length=40):
        """
        自适应维纳滤波 - 基于局部统计特性的自适应处理
        
        原理:
        自适应维纳滤波根据信号的局部统计特性动态调整滤波参数，
        可以更好地适应气泡脉动的时变特性。
        
        参数:
            data: 输入数据
            noise_estimate_window: 噪声估计窗口长度
            filter_length: 滤波器长度
            
        返回:
            处理后的数据
        """
        if data.ndim == 1:
            data = data.reshape(-1, 1)
            
        n_samples, n_traces = data.shape
        output = np.zeros_like(data)
        
        for trace_idx in range(n_traces):
            trace = data[:, trace_idx]
            
            # 估计噪声方差（使用数据尾部）
            if n_samples > noise_estimate_window:
                noise_var = np.var(trace[-noise_estimate_window:])
            else:
                noise_var = np.var(trace) * 0.1
                
            # 分段处理
            segment_length = filter_length * 4
            n_segments = n_samples // segment_length
            
            for seg_idx in range(n_segments):
                start = seg_idx * segment_length
                end = min(start + segment_length, n_samples)
                segment = trace[start:end]
                
                # 局部自相关
                local_autocorr = np.correlate(segment, segment, mode='full')
                local_autocorr = local_autocorr[len(local_autocorr)//2:]
                local_autocorr = local_autocorr[:filter_length]
                
                # 维纳滤波
                R = toeplitz(local_autocorr)
                R += noise_var * np.eye(filter_length)
                
                d = np.zeros(filter_length)
                d[0] = local_autocorr[0]
                
                try:
                    wiener_coef = np.linalg.solve(R, d)
                    output[start:end, trace_idx] = signal.convolve(segment, wiener_coef, mode='same')
                except np.linalg.LinAlgError:
                    output[start:end, trace_idx] = segment
                    
            # 处理剩余部分
            if n_segments * segment_length < n_samples:
                output[n_segments * segment_length:, trace_idx] = trace[n_segments * segment_length:]
                
        return output
    
    def bandpass_filter(self, data, lowcut, highcut, order=4):
        """
        带通滤波器 - 保留目标频带，压制气泡低频成分
        
        参数:
            data: 输入数据
            lowcut: 低截止频率 (Hz)
            highcut: 高截止频率 (Hz)
            order: 滤波器阶数
            
        返回:
            处理后的数据
        """
        if data.ndim == 1:
            data = data.reshape(-1, 1)
            
        n_samples, n_traces = data.shape
        output = np.zeros_like(data)
        
        nyquist = 0.5 * self.sampling_rate
        low = lowcut / nyquist
        high = highcut / nyquist
        
        b, a = signal.butter(order, [low, high], btype='band')
        
        for trace_idx in range(n_traces):
            output[:, trace_idx] = signal.filtfilt(b, a, data[:, trace_idx])
            
        return output
    
    def compute_spectrum(self, data):
        """
        计算频谱用于分析
        
        参数:
            data: 输入数据
            
        返回:
            freqs: 频率数组
            amplitude: 振幅谱
        """
        if data.ndim == 1:
            data = data.reshape(-1, 1)
            
        spectrum = fft(data, axis=0)
        freqs = fftfreq(data.shape[0], self.dt)
        
        # 只保留正频率
        positive_freq_idx = freqs >= 0
        freqs = freqs[positive_freq_idx]
        amplitude = np.abs(spectrum[positive_freq_idx, :])
        
        # 平均所有道
        amplitude_avg = np.mean(amplitude, axis=1)
        
        return freqs, amplitude_avg
    
    def quality_metrics(self, original_data, processed_data):
        """
        计算处理质量指标
        
        参数:
            original_data: 原始数据
            processed_data: 处理后数据
            
        返回:
            metrics: 包含各种质量指标的字典
        """
        # 信噪比改善
        noise = original_data - processed_data
        signal_power = np.mean(processed_data ** 2)
        noise_power = np.mean(noise ** 2)
        
        if noise_power > 0:
            snr_improvement = 10 * np.log10(signal_power / noise_power)
        else:
            snr_improvement = np.inf
            
        # 相关系数
        correlation = np.corrcoef(original_data.flatten(), processed_data.flatten())[0, 1]
        
        # 能量保持率
        original_energy = np.sum(original_data ** 2)
        processed_energy = np.sum(processed_data ** 2)
        energy_ratio = processed_energy / original_energy if original_energy > 0 else 0
        
        metrics = {
            'snr_improvement_db': snr_improvement,
            'correlation': correlation,
            'energy_ratio': energy_ratio,
            'rms_original': np.sqrt(np.mean(original_data ** 2)),
            'rms_processed': np.sqrt(np.mean(processed_data ** 2))
        }
        
        return metrics


def plot_comparison(original, processed, sampling_rate=1000.0, trace_idx=0):
    """
    绘制原始数据和处理后数据的对比图
    
    参数:
        original: 原始数据
        processed: 处理后数据
        sampling_rate: 采样率
        trace_idx: 要显示的道号
    """
    if original.ndim == 1:
        original = original.reshape(-1, 1)
    if processed.ndim == 1:
        processed = processed.reshape(-1, 1)
        
    n_samples = original.shape[0]
    time = np.arange(n_samples) / sampling_rate * 1000  # 转换为毫秒
    
    fig, axes = plt.subplots(3, 2, figsize=(14, 10))
    
    # 时间域对比
    axes[0, 0].plot(time, original[:, trace_idx], 'b-', linewidth=0.8, label='原始数据')
    axes[0, 0].set_xlabel('时间 (ms)')
    axes[0, 0].set_ylabel('振幅')
    axes[0, 0].set_title('原始地震数据')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()
    
    axes[0, 1].plot(time, processed[:, trace_idx], 'r-', linewidth=0.8, label='处理后数据')
    axes[0, 1].set_xlabel('时间 (ms)')
    axes[0, 1].set_ylabel('振幅')
    axes[0, 1].set_title('处理后地震数据')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()
    
    # 频谱对比
    suppressor = AirgunBubbleSuppressor(sampling_rate)
    freqs_orig, amp_orig = suppressor.compute_spectrum(original)
    freqs_proc, amp_proc = suppressor.compute_spectrum(processed)
    
    axes[1, 0].plot(freqs_orig, amp_orig, 'b-', linewidth=1.0)
    axes[1, 0].set_xlabel('频率 (Hz)')
    axes[1, 0].set_ylabel('振幅谱')
    axes[1, 0].set_title('原始数据频谱')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_xlim([0, sampling_rate/2])
    
    axes[1, 1].plot(freqs_proc, amp_proc, 'r-', linewidth=1.0)
    axes[1, 1].set_xlabel('频率 (Hz)')
    axes[1, 1].set_ylabel('振幅谱')
    axes[1, 1].set_title('处理后数据频谱')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].set_xlim([0, sampling_rate/2])
    
    # 差异（被移除的气泡脉动）
    difference = original[:, trace_idx] - processed[:, trace_idx]
    axes[2, 0].plot(time, difference, 'g-', linewidth=0.8)
    axes[2, 0].set_xlabel('时间 (ms)')
    axes[2, 0].set_ylabel('振幅')
    axes[2, 0].set_title('移除的气泡脉动信号')
    axes[2, 0].grid(True, alpha=0.3)
    
    # 质量指标
    metrics = suppressor.quality_metrics(original, processed)
    metrics_text = f"""质量指标:
    信噪比改善: {metrics['snr_improvement_db']:.2f} dB
    相关系数: {metrics['correlation']:.4f}
    能量保持率: {metrics['energy_ratio']:.4f}
    原始RMS: {metrics['rms_original']:.6f}
    处理后RMS: {metrics['rms_processed']:.6f}
    """
    
    axes[2, 1].text(0.1, 0.5, metrics_text, fontsize=11, verticalalignment='center',
                    family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    axes[2, 1].axis('off')
    axes[2, 1].set_title('处理质量评估')
    
    plt.tight_layout()
    return fig


if __name__ == "__main__":
    print("气枪气泡脉动压制程序")
    print("=" * 60)
    print("该模块提供多种气泡脉动压制方法:")
    print("1. 预测反褶积 (Predictive Deconvolution)")
    print("2. 签名反褶积 (Signature Deconvolution)")
    print("3. 陷波滤波 (Notch Filter)")
    print("4. 匹配滤波 (Matched Filter)")
    print("5. 频谱白化 (Spectral Whitening)")
    print("6. 自适应维纳滤波 (Adaptive Wiener Filter)")
    print("7. 带通滤波 (Bandpass Filter)")
    print("=" * 60)
