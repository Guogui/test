"""
Fast Fourier Transform (FFT) Implementation
Using the Cooley-Tukey algorithm for efficient computation.
"""

import math
import cmath


def fft(x):
    """
    Compute the Fast Fourier Transform (FFT) of a sequence.
    
    This implementation uses the Cooley-Tukey algorithm, which is a 
    divide-and-conquer approach that recursively breaks down the DFT 
    into smaller DFTs.
    
    Args:
        x: Input sequence (list or array of numbers)
        
    Returns:
        List of complex numbers representing the FFT of the input
        
    Time Complexity: O(N log N) where N is the length of the input
    """
    N = len(x)
    
    # Base case: if input has only one element, return it
    if N <= 1:
        return x
    
    # For optimal performance, pad to nearest power of 2
    if N & (N - 1) != 0:  # Check if N is not a power of 2
        next_pow2 = 2 ** math.ceil(math.log2(N))
        x = list(x) + [0] * (next_pow2 - N)
        N = next_pow2
    
    # Divide: split into even and odd indices
    even = fft([x[i] for i in range(0, N, 2)])
    odd = fft([x[i] for i in range(1, N, 2)])
    
    # Conquer: combine the results
    T = []
    for k in range(N // 2):
        # Twiddle factor: e^(-2πik/N)
        t = cmath.exp(-2j * cmath.pi * k / N) * odd[k]
        T.append(t)
    
    # Combine results using the FFT butterfly operation
    result = [0] * N
    for k in range(N // 2):
        result[k] = even[k] + T[k]
        result[k + N // 2] = even[k] - T[k]
    
    return result


def ifft(X):
    """
    Compute the Inverse Fast Fourier Transform (IFFT) of a sequence.
    
    The IFFT converts from frequency domain back to time domain.
    
    Args:
        X: Input sequence in frequency domain (list of complex numbers)
        
    Returns:
        List of complex numbers representing the IFFT (time domain signal)
    """
    N = len(X)
    
    # Take complex conjugate
    X_conj = [complex(x.real, -x.imag) for x in X]
    
    # Apply FFT
    result = fft(X_conj)
    
    # Take complex conjugate again and scale by 1/N
    result = [complex(x.real / N, -x.imag / N) for x in result]
    
    return result


def fft_iterative(x):
    """
    Iterative implementation of FFT using bit-reversal.
    
    This is a more efficient, non-recursive version of the FFT algorithm.
    
    Args:
        x: Input sequence (list or array of numbers)
        
    Returns:
        List of complex numbers representing the FFT of the input
    """
    N = len(x)
    
    # Pad to nearest power of 2 if necessary
    if N & (N - 1) != 0:
        next_pow2 = 2 ** math.ceil(math.log2(N))
        x = list(x) + [0] * (next_pow2 - N)
        N = next_pow2
    
    # Convert to complex if needed
    X = [complex(val) for val in x]
    
    # Bit-reversal permutation
    j = 0
    for i in range(1, N):
        bit = N >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        
        if i < j:
            X[i], X[j] = X[j], X[i]
    
    # Iterative FFT computation
    length = 2
    while length <= N:
        angle = -2 * cmath.pi / length
        wlen = cmath.exp(1j * angle)
        
        for i in range(0, N, length):
            w = 1 + 0j
            for j in range(length // 2):
                u = X[i + j]
                v = X[i + j + length // 2] * w
                X[i + j] = u + v
                X[i + j + length // 2] = u - v
                w *= wlen
        
        length *= 2
    
    return X


def fft2d(matrix):
    """
    Compute 2D FFT of a matrix.
    
    Applies FFT to each row, then to each column.
    
    Args:
        matrix: 2D list/array of numbers
        
    Returns:
        2D list of complex numbers representing the 2D FFT
    """
    # FFT on rows
    rows_fft = [fft(row) for row in matrix]
    
    # Transpose
    transposed = list(zip(*rows_fft))
    
    # FFT on columns (which are now rows)
    cols_fft = [fft(list(col)) for col in transposed]
    
    # Transpose back
    result = list(zip(*cols_fft))
    
    return [list(row) for row in result]


if __name__ == "__main__":
    # Example usage
    print("FFT Implementation Demo")
    print("=" * 50)
    
    # Example 1: Simple signal
    signal = [1, 1, 1, 1, 0, 0, 0, 0]
    print(f"\nInput signal: {signal}")
    
    freq_domain = fft(signal)
    print(f"\nFFT result (frequency domain):")
    for i, val in enumerate(freq_domain):
        if abs(val) > 1e-10:  # Only print non-zero values
            print(f"  Frequency bin {i}: {val:.4f}")
    
    # Verify with IFFT
    reconstructed = ifft(freq_domain)
    print(f"\nIFFT result (reconstructed signal):")
    print(f"  {[round(x.real, 6) for x in reconstructed]}")
    
    # Example 2: Sine wave
    print("\n" + "=" * 50)
    print("Sine wave example:")
    N = 16
    sine_wave = [math.sin(2 * math.pi * 2 * i / N) for i in range(N)]
    print(f"Input: sine wave with frequency 2")
    
    freq = fft(sine_wave)
    print(f"\nDominant frequencies (magnitude > 0.1):")
    for i, val in enumerate(freq):
        mag = abs(val)
        if mag > 0.1:
            print(f"  Frequency bin {i}: magnitude = {mag:.4f}")
