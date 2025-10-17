"""
Test suite for FFT implementation
"""

import math
import cmath
from fft import fft, ifft, fft_iterative, fft2d


def test_fft_basic():
    """Test FFT with a simple known case"""
    x = [1, 1, 1, 1, 0, 0, 0, 0]
    result = fft(x)
    
    # The DC component should be 4 (sum of all inputs)
    assert abs(result[0] - 4) < 1e-10, f"DC component should be 4, got {result[0]}"
    
    print("✓ Basic FFT test passed")


def test_fft_impulse():
    """Test FFT with impulse signal (single 1, rest 0s)"""
    x = [1, 0, 0, 0, 0, 0, 0, 0]
    result = fft(x)
    
    # FFT of impulse should be all 1s
    for i, val in enumerate(result):
        assert abs(val - 1) < 1e-10, f"Impulse FFT bin {i} should be 1, got {val}"
    
    print("✓ Impulse FFT test passed")


def test_fft_constant():
    """Test FFT with constant signal"""
    x = [5, 5, 5, 5, 5, 5, 5, 5]
    result = fft(x)
    
    # Only DC component should be non-zero (= 40)
    assert abs(result[0] - 40) < 1e-10, f"DC should be 40, got {result[0]}"
    for i in range(1, len(result)):
        assert abs(result[i]) < 1e-10, f"Bin {i} should be 0, got {result[i]}"
    
    print("✓ Constant signal FFT test passed")


def test_ifft_reconstruction():
    """Test that IFFT(FFT(x)) = x"""
    x = [1, 2, 3, 4, 5, 6, 7, 8]
    freq_domain = fft(x)
    reconstructed = ifft(freq_domain)
    
    for i, (orig, recon) in enumerate(zip(x, reconstructed)):
        assert abs(orig - recon.real) < 1e-10, \
            f"Position {i}: expected {orig}, got {recon.real}"
        assert abs(recon.imag) < 1e-10, \
            f"Position {i}: imaginary part should be 0, got {recon.imag}"
    
    print("✓ IFFT reconstruction test passed")


def test_fft_sine_wave():
    """Test FFT with a pure sine wave"""
    N = 32
    freq = 4  # Frequency of sine wave
    
    # Generate sine wave
    x = [math.sin(2 * math.pi * freq * i / N) for i in range(N)]
    result = fft(x)
    
    # Find the peak
    magnitudes = [abs(val) for val in result]
    max_mag_idx = magnitudes.index(max(magnitudes))
    
    # Peak should be at frequency bin 4 or N-4 (due to symmetry)
    assert max_mag_idx == freq or max_mag_idx == N - freq, \
        f"Peak should be at bin {freq} or {N-freq}, got {max_mag_idx}"
    
    print("✓ Sine wave FFT test passed")


def test_fft_parseval():
    """Test Parseval's theorem: energy conservation"""
    x = [1, 2, 3, 4, 5, 6, 7, 8]
    X = fft(x)
    
    # Energy in time domain
    time_energy = sum(val**2 for val in x)
    
    # Energy in frequency domain (scaled by N)
    freq_energy = sum(abs(val)**2 for val in X) / len(x)
    
    assert abs(time_energy - freq_energy) < 1e-8, \
        f"Energy not conserved: time={time_energy}, freq={freq_energy}"
    
    print("✓ Parseval's theorem test passed")


def test_fft_linearity():
    """Test linearity: FFT(a*x + b*y) = a*FFT(x) + b*FFT(y)"""
    x = [1, 2, 3, 4, 5, 6, 7, 8]
    y = [8, 7, 6, 5, 4, 3, 2, 1]
    a, b = 2, 3
    
    # Compute FFT(a*x + b*y)
    combined = [a*xi + b*yi for xi, yi in zip(x, y)]
    fft_combined = fft(combined)
    
    # Compute a*FFT(x) + b*FFT(y)
    fft_x = fft(x)
    fft_y = fft(y)
    linear_combo = [a*fx + b*fy for fx, fy in zip(fft_x, fft_y)]
    
    # Compare
    for i, (c1, c2) in enumerate(zip(fft_combined, linear_combo)):
        assert abs(c1 - c2) < 1e-10, \
            f"Linearity failed at bin {i}: {c1} vs {c2}"
    
    print("✓ Linearity test passed")


def test_fft_iterative_vs_recursive():
    """Test that iterative and recursive implementations match"""
    x = [1, 4, 2, 7, 3, 6, 5, 8]
    
    recursive_result = fft(x)
    iterative_result = fft_iterative(x)
    
    assert len(recursive_result) == len(iterative_result), \
        "Results have different lengths"
    
    for i, (rec, it) in enumerate(zip(recursive_result, iterative_result)):
        assert abs(rec - it) < 1e-10, \
            f"Mismatch at bin {i}: recursive={rec}, iterative={it}"
    
    print("✓ Iterative vs Recursive test passed")


def test_fft_complex_input():
    """Test FFT with complex input"""
    x = [complex(1, 2), complex(3, 4), complex(5, 6), complex(7, 8)]
    result = fft(x)
    
    # Just check it doesn't crash and has correct length
    assert len(result) == 4, f"Expected length 4, got {len(result)}"
    
    print("✓ Complex input test passed")


def test_fft2d_basic():
    """Test 2D FFT with simple matrix"""
    matrix = [
        [1, 2, 3, 4],
        [5, 6, 7, 8],
        [9, 10, 11, 12],
        [13, 14, 15, 16]
    ]
    
    result = fft2d(matrix)
    
    # Check dimensions
    assert len(result) == 4, "Output should have 4 rows"
    assert len(result[0]) == 4, "Output should have 4 columns"
    
    # DC component should be sum of all elements
    dc = result[0][0]
    expected_dc = sum(sum(row) for row in matrix)
    assert abs(dc - expected_dc) < 1e-10, \
        f"DC component should be {expected_dc}, got {dc}"
    
    print("✓ 2D FFT test passed")


def test_fft_non_power_of_2():
    """Test FFT with non-power-of-2 length (should auto-pad)"""
    x = [1, 2, 3, 4, 5]  # Length 5, not a power of 2
    result = fft(x)
    
    # Should be padded to 8 (next power of 2)
    assert len(result) == 8, f"Expected length 8 after padding, got {len(result)}"
    
    print("✓ Non-power-of-2 test passed")


def run_all_tests():
    """Run all test cases"""
    print("\n" + "=" * 60)
    print("Running FFT Test Suite")
    print("=" * 60 + "\n")
    
    tests = [
        test_fft_basic,
        test_fft_impulse,
        test_fft_constant,
        test_ifft_reconstruction,
        test_fft_sine_wave,
        test_fft_parseval,
        test_fft_linearity,
        test_fft_iterative_vs_recursive,
        test_fft_complex_input,
        test_fft2d_basic,
        test_fft_non_power_of_2,
    ]
    
    failed = 0
    for test in tests:
        try:
            test()
        except AssertionError as e:
            print(f"✗ {test.__name__} FAILED: {e}")
            failed += 1
        except Exception as e:
            print(f"✗ {test.__name__} ERROR: {e}")
            failed += 1
    
    print("\n" + "=" * 60)
    print(f"Tests completed: {len(tests) - failed}/{len(tests)} passed")
    if failed == 0:
        print("All tests PASSED! ✓")
    else:
        print(f"{failed} test(s) FAILED")
    print("=" * 60 + "\n")
    
    return failed == 0


if __name__ == "__main__":
    run_all_tests()
