# Fast Fourier Transform (FFT) Implementation

A comprehensive Python implementation of the Fast Fourier Transform algorithm using the Cooley-Tukey approach.

## Features

- **Recursive FFT**: Classic divide-and-conquer implementation
- **Iterative FFT**: More efficient, non-recursive version using bit-reversal
- **Inverse FFT (IFFT)**: Convert from frequency domain back to time domain
- **2D FFT**: For matrix/image processing applications
- **Auto-padding**: Automatically pads input to nearest power of 2 for optimal performance

## Files

- `fft.py` - Main FFT implementation with multiple algorithms
- `test_fft.py` - Comprehensive test suite with 11 test cases

## Usage

### Basic FFT

```python
from fft import fft, ifft

# Compute FFT of a signal
signal = [1, 1, 1, 1, 0, 0, 0, 0]
freq_domain = fft(signal)

# Reconstruct original signal with IFFT
reconstructed = ifft(freq_domain)
```

### Iterative FFT (faster for large inputs)

```python
from fft import fft_iterative

signal = [1, 2, 3, 4, 5, 6, 7, 8]
freq_domain = fft_iterative(signal)
```

### 2D FFT (for images/matrices)

```python
from fft import fft2d

matrix = [
    [1, 2, 3, 4],
    [5, 6, 7, 8],
    [9, 10, 11, 12],
    [13, 14, 15, 16]
]
freq_2d = fft2d(matrix)
```

## Algorithm Details

The implementation uses the **Cooley-Tukey algorithm**, which:
- Achieves O(N log N) time complexity (vs O(N²) for naive DFT)
- Uses divide-and-conquer to recursively split the problem
- Applies the "butterfly" operation to combine results
- Automatically pads to the nearest power of 2 for efficiency

## Running Tests

```bash
python3 test_fft.py
```

All 11 tests verify:
- Basic FFT correctness
- Impulse and constant signals
- IFFT reconstruction (FFT(IFFT(x)) = x)
- Sine wave frequency detection
- Parseval's theorem (energy conservation)
- Linearity property
- Recursive vs iterative implementation equivalence
- Complex number support
- 2D FFT functionality
- Non-power-of-2 input handling

## Running Demo

```bash
python3 fft.py
```

This runs example demonstrations showing FFT applied to step functions and sine waves.

## Applications

- Signal processing and analysis
- Audio compression (MP3, AAC)
- Image compression (JPEG)
- Polynomial multiplication
- Solving partial differential equations
- Spectral analysis
- Digital filtering
