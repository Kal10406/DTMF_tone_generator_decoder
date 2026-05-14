# -*- coding: utf-8 -*-
"""
Created on Thu May 14 17:48:00 2026

@author: kalpana.s
"""

# =============================================================================
#  DTMF (Dual Tone Multi Frequency) Tone Generator and Decoder
# =============================================================================
#
#  Author  : [Your Name]
#  College : [Your College Name], ECE Department
#  Year    : Final Year Project, 2024-25
#
#  What is DTMF?
#  -------------
#  Every time you press a key on a phone keypad, your phone does NOT send
#  the number digitally. Instead, it plays TWO sine waves simultaneously.
#  The combination of these two frequencies uniquely identifies each key.
#
#  This is called DTMF — the standard defined by ITU-T Q.23.
#  It has been used in telephone networks since the 1960s.
#
#  What this project does:
#  -----------------------
#  1. Generates DTMF tones for any phone key (0-9, *, #)
#  2. Adds Gaussian noise to simulate real-world phone line conditions
#  3. Decodes the pressed key using the Goertzel Algorithm
#  4. Plots the time-domain signal and frequency-domain power spectrum
#  5. Tests decoder accuracy across different noise levels
#
#  Libraries used:
#  ---------------
#  numpy      -> signal generation and math
#  matplotlib -> plotting graphs
#  scipy      -> saving audio as .wav file
#
#  How to run:
#  -----------
#  pip install numpy matplotlib scipy
#  python dtmf_decoder.py
#
# =============================================================================

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import os


# =============================================================================
#  SECTION 1 — DTMF FREQUENCY TABLE
# =============================================================================
#
#  The phone keypad is a 4x3 grid.
#  Each ROW has one frequency. Each COLUMN has one frequency.
#  Pressing a key plays BOTH its row and column frequency at the same time.
#
#  Standard DTMF frequency table (ITU-T Q.23):
#
#              1209 Hz    1336 Hz    1477 Hz
#    697 Hz  [   1    ] [   2    ] [   3    ]
#    770 Hz  [   4    ] [   5    ] [   6    ]
#    852 Hz  [   7    ] [   8    ] [   9    ]
#    941 Hz  [   *    ] [   0    ] [   #    ]
#
#  Example: Pressing '5' generates 770 Hz + 1336 Hz simultaneously.
#

ROW_FREQS = [697, 770, 852, 941]       # Hz — one per row (top to bottom)
COL_FREQS = [1209, 1336, 1477]         # Hz — one per column (left to right)

# 2D keypad layout matching the frequency table above
KEYPAD = [
    ['1', '2', '3'],
    ['4', '5', '6'],
    ['7', '8', '9'],
    ['*', '0', '#']
]

# Build forward lookup: key -> (row_freq, col_freq)
# Example: '5' -> (770, 1336)
KEY_TO_FREQS = {}
for row_index, row in enumerate(KEYPAD):
    for col_index, key in enumerate(row):
        KEY_TO_FREQS[key] = (ROW_FREQS[row_index], COL_FREQS[col_index])

# Build reverse lookup: (row_freq, col_freq) -> key
# Example: (770, 1336) -> '5'
FREQS_TO_KEY = {v: k for k, v in KEY_TO_FREQS.items()}

# All 7 standard DTMF frequencies combined
ALL_DTMF_FREQS = ROW_FREQS + COL_FREQS


# =============================================================================
#  SECTION 2 — DTMF TONE GENERATOR
# =============================================================================

def generate_dtmf_tone(key, duration=0.5, sample_rate=8000, noise_level=0.1):
    """
    Generates the audio signal for a given phone key press.

    How it works:
    -------------
    A DTMF tone is simply two sine waves added together.
    For key '5' (row=770 Hz, col=1336 Hz):
        signal = sin(2*pi*770*t) + sin(2*pi*1336*t)

    We add Gaussian noise on top to simulate real phone line interference.

    Parameters:
    -----------
    key         : str   — Phone key to simulate ('0'-'9', '*', '#')
    duration    : float — Length of the tone in seconds (default 0.5s)
    sample_rate : int   — Number of samples per second
                          8000 Hz is the telephone standard (G.711)
    noise_level : float — Gaussian noise amplitude
                          0.0 = perfectly clean signal
                          0.3 = moderate noise (realistic)
                          0.8 = heavy noise (stress test)

    Returns:
    --------
    t      : numpy array — Time axis (in seconds)
    signal : numpy array — The audio signal (dual tone + noise)
    """

    if key not in KEY_TO_FREQS:
        raise ValueError(f"Invalid key '{key}'. Valid keys: 0-9, *, #")

    # Get the two frequencies for this key from the lookup table
    f_row, f_col = KEY_TO_FREQS[key]

    # Create time axis: from 0 to 'duration' seconds
    # int(sample_rate * duration) gives us total number of samples
    # Example: 0.5s at 8000 Hz = 4000 samples
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)

    # Generate two pure sine waves — one for row, one for column
    # Formula: A * sin(2 * pi * frequency * time)
    sine_row = np.sin(2 * np.pi * f_row * t)
    sine_col = np.sin(2 * np.pi * f_col * t)

    # Mix both sine waves by simple addition — this is the DTMF signal
    signal = sine_row + sine_col

    # Add Gaussian (white) noise to simulate phone line interference
    # np.random.randn() produces samples from N(0,1) distribution
    noise  = noise_level * np.random.randn(len(t))
    signal = signal + noise

    print(f"  Key '{key}'  ->  Row: {f_row} Hz  +  Col: {f_col} Hz  |  Noise: {noise_level}")

    return t, signal


# =============================================================================
#  SECTION 3 — GOERTZEL ALGORITHM
# =============================================================================

def goertzel(signal, target_freq, sample_rate):
    """
    Calculates how strongly a specific frequency is present in a signal.

    Why Goertzel instead of FFT?
    ----------------------------
    FFT computes power at ALL frequencies — useful when you don't know
    which frequencies to expect.

    Goertzel computes power at ONLY ONE specific frequency — much more
    efficient when you already know which frequencies to look for.

    Since DTMF only uses 7 known frequencies, running Goertzel 7 times
    is far cheaper than computing a full FFT.

    How it works:
    -------------
    Goertzel is a second-order IIR (Infinite Impulse Response) digital
    filter tuned to resonate at exactly the target frequency.

    Step 1 — Find the frequency bin closest to our target:
        k = round(N * f_target / f_sample)

    Step 2 — Compute the filter coefficient:
        omega = 2 * pi * k / N
        coeff = 2 * cos(omega)

    Step 3 — Run the recurrence relation for every sample x[n]:
        s[n] = x[n] + coeff * s[n-1] - s[n-2]
        (start with s[-1] = s[-2] = 0)

    Step 4 — Compute final power from the last two states:
        Power = s[N-2]^2 + s[N-1]^2 - coeff * s[N-1] * s[N-2]

    A HIGH power value means the target frequency is PRESENT in the signal.
    A LOW power value means it is ABSENT.

    Parameters:
    -----------
    signal      : numpy array — Input audio signal
    target_freq : float       — The frequency to check (Hz)
    sample_rate : int         — Samples per second

    Returns:
    --------
    power : float — Energy of target frequency in the signal
    """

    N = len(signal)

    # Step 1 — Find the nearest frequency bin
    k = round(N * target_freq / sample_rate)

    # Step 2 — Compute angular frequency and filter coefficient
    omega = 2 * np.pi * k / N
    coeff = 2 * np.cos(omega)

    # Step 3 — Run the Goertzel recurrence over the entire signal
    s_prev1 = 0.0    # Holds s[n-1], initialized to 0
    s_prev2 = 0.0    # Holds s[n-2], initialized to 0

    for sample in signal:
        s_current = sample + coeff * s_prev1 - s_prev2
        s_prev2   = s_prev1      # Shift: s[n-2] <- s[n-1]
        s_prev1   = s_current    # Shift: s[n-1] <- s[n]

    # Step 4 — Compute power from the final two filter states
    power = s_prev2**2 + s_prev1**2 - coeff * s_prev1 * s_prev2

    return power


# =============================================================================
#  SECTION 4 — DTMF DECODER
# =============================================================================

def decode_dtmf(signal, sample_rate=8000, threshold=50):
    """
    Detects which DTMF key was pressed in a given audio signal.

    Decoding strategy:
    ------------------
    1. Run Goertzel on all 7 DTMF frequencies to measure their power.
    2. Find which ROW frequency (697/770/852/941) has the highest power.
    3. Find which COL frequency (1209/1336/1477) has the highest power.
    4. Look up which key corresponds to that (row_freq, col_freq) pair.
    5. Reject result if power is below threshold (protects against noise).

    This is exactly how real telephone exchanges decoded DTMF in hardware.

    Parameters:
    -----------
    signal      : numpy array — Audio signal to analyze
    sample_rate : int         — Samples per second (must match generator)
    threshold   : float       — Minimum Goertzel power to accept a tone
                                Raise if false positives on noise.
                                Lower if missing valid tones.

    Returns:
    --------
    detected_key : str or None — The decoded key, or None if not detected
    powers       : dict        — {frequency: power} for all 7 DTMF freqs
    """

    # Step 1 — Compute Goertzel power at each of the 7 DTMF frequencies
    powers = {}
    for freq in ALL_DTMF_FREQS:
        powers[freq] = goertzel(signal, freq, sample_rate)

    # Step 2 — Separate row and column powers, find strongest in each group
    row_powers = {f: powers[f] for f in ROW_FREQS}
    col_powers = {f: powers[f] for f in COL_FREQS}

    best_row_freq = max(row_powers, key=row_powers.get)
    best_col_freq = max(col_powers, key=col_powers.get)

    # Step 3 — Reject if power is below threshold (likely just noise)
    if row_powers[best_row_freq] < threshold or col_powers[best_col_freq] < threshold:
        print("  [WARN] Signal too weak — could not decode key.")
        return None, powers

    # Step 4 — Look up the key for this frequency pair
    detected_key = FREQS_TO_KEY.get((best_row_freq, best_col_freq), None)

    return detected_key, powers


# =============================================================================
#  SECTION 5 — PLOTTING
# =============================================================================

def plot_dtmf_analysis(t, signal, key, powers, sample_rate=8000, save_path=None):
    """
    Generates a two-panel analysis plot for a DTMF signal.

    Left panel  — Time Domain
        Shows the raw waveform for the first 400 samples.
        You can see the two sine waves visually interfering/mixing.

    Right panel — Goertzel Power Spectrum
        Bar chart of power at each of the 7 DTMF frequencies.
        Red  bars = Row frequencies  (lower range: 697-941 Hz)
        Green bars = Column frequencies (higher range: 1209-1477 Hz)
        Gold border = The two detected (winning) frequencies

    Parameters:
    -----------
    t         : numpy array — Time axis from generate_dtmf_tone()
    signal    : numpy array — Audio signal from generate_dtmf_tone()
    key       : str         — The actual key pressed (used for title)
    powers    : dict        — Goertzel powers from decode_dtmf()
    save_path : str or None — If given, saves the plot to this file path
    """

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    fig.suptitle(
        f"DTMF Signal Analysis  |  Key Pressed: '{key}'",
        fontsize=14, fontweight='bold', y=1.01
    )

    # ── Left: Time Domain ──────────────────────────────────────────────────
    ax1 = axes[0]
    ax1.plot(t[:400], signal[:400], color='steelblue', linewidth=1.0)
    ax1.set_title("Time Domain — Mixed Dual Tone Signal (first 400 samples)")
    ax1.set_xlabel("Time (seconds)")
    ax1.set_ylabel("Amplitude")
    ax1.grid(True, alpha=0.3)
    ax1.axhline(0, color='black', linewidth=0.5)

    # ── Right: Goertzel Power at each DTMF frequency ───────────────────────
    ax2 = axes[1]

    freqs      = list(powers.keys())
    pows       = list(powers.values())
    bar_colors = ['tomato' if f in ROW_FREQS else 'mediumseagreen' for f in freqs]

    bars = ax2.bar(
        [f"{f} Hz" for f in freqs],
        pows,
        color=bar_colors,
        edgecolor='white',
        linewidth=0.5,
        width=0.6
    )

    ax2.set_title("Goertzel Power Spectrum at DTMF Frequencies")
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_ylabel("Power (Goertzel output)")
    ax2.grid(True, axis='y', alpha=0.3)
    ax2.tick_params(axis='x', rotation=30)

    # Highlight the two winning (detected) frequencies with a gold border
    f_row, f_col = KEY_TO_FREQS[key]
    for bar, freq in zip(bars, freqs):
        if freq in (f_row, f_col):
            bar.set_edgecolor('gold')
            bar.set_linewidth(2.5)

    # Add a legend to explain colors
    legend_handles = [
        Patch(color='tomato',         label='Row Frequencies (697-941 Hz)'),
        Patch(color='mediumseagreen', label='Column Frequencies (1209-1477 Hz)'),
        Patch(facecolor='white', edgecolor='gold', linewidth=2,
              label='Detected Pair (decoded key)')
    ]
    ax2.legend(handles=legend_handles, fontsize=8)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Plot saved -> {save_path}")

    plt.show()


# =============================================================================
#  SECTION 6 — NOISE ROBUSTNESS TEST
# =============================================================================

def test_noise_robustness(key='5', sample_rate=8000, trials=20):
    """
    Tests decoder accuracy across a range of noise levels.

    Why this matters:
    -----------------
    Real phone lines have varying noise. A good decoder should work
    correctly even at moderate noise levels, and degrade gracefully
    (not randomly) at very high noise.

    Method:
    -------
    For each noise level, we generate 'trials' different noisy signals
    for the same key and see how many are decoded correctly.

    Parameters:
    -----------
    key         : str — Key to test (default '5')
    sample_rate : int — Samples per second
    trials      : int — Number of attempts per noise level
    """

    print("\n" + "=" * 55)
    print(f"  NOISE ROBUSTNESS TEST  (testing key '{key}', {trials} trials each)")
    print("=" * 55)
    print(f"  {'Noise Level':<15} {'Correct':<12} {'Accuracy':<12} Visual")
    print("  " + "-" * 50)

    noise_levels = [0.0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0]

    for noise in noise_levels:
        correct = 0
        for _ in range(trials):
            _, signal = generate_dtmf_tone(
                key, duration=0.5, sample_rate=sample_rate, noise_level=noise
            )
            detected, _ = decode_dtmf(signal, sample_rate)
            if detected == key:
                correct += 1

        accuracy  = correct / trials * 100
        # ASCII progress bar (each block = 5%)
        bar = '█' * int(accuracy / 5) + '░' * (20 - int(accuracy / 5))
        print(f"  {noise:<15.1f} {correct}/{trials:<10}  {accuracy:5.1f}%   {bar}")


# =============================================================================
#  MAIN — ENTRY POINT
# =============================================================================

if __name__ == "__main__":

    SAMPLE_RATE = 8000      # Standard telephone sample rate (G.711 standard)
    NOISE_LEVEL = 0.3       # Moderate noise level — realistic phone line
    OUTPUT_DIR  = "outputs"

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── TEST 1: Decode individual keys ─────────────────────────────────────
    print("=" * 55)
    print("  DTMF DECODER  —  Individual Key Test")
    print("=" * 55)

    test_keys = ['1', '5', '9', '*', '0', '#']

    for key in test_keys:
        print(f"\n[Testing key '{key}']")

        t, signal = generate_dtmf_tone(
            key, duration=0.5, sample_rate=SAMPLE_RATE, noise_level=NOISE_LEVEL
        )

        detected, powers = decode_dtmf(signal, sample_rate=SAMPLE_RATE)

        status = "CORRECT" if detected == key else f"WRONG (got '{detected}')"
        print(f"  Result: '{detected}'  ->  {status}")

        # Generate and save the analysis plot for key '5'
        if key == '5':
            plot_path = os.path.join(OUTPUT_DIR, f"dtmf_analysis_key_{key}.png")
            plot_dtmf_analysis(t, signal, key, powers, SAMPLE_RATE, save_path=plot_path)

    # ── TEST 2: Decode a full phone number sequence ─────────────────────────
    print("\n" + "=" * 55)
    print("  DTMF DECODER  —  Phone Number Sequence Test")
    print("=" * 55)

    phone_digits   = ['9', '8', '7', '6', '5', '4', '3', '2', '1', '0']
    decoded_digits = []

    print(f"\n  Encoding and decoding: {' '.join(phone_digits)}\n")

    for key in phone_digits:
        _, signal = generate_dtmf_tone(
            key, duration=0.3, sample_rate=SAMPLE_RATE, noise_level=NOISE_LEVEL
        )
        detected, _ = decode_dtmf(signal, SAMPLE_RATE)
        decoded_digits.append(detected if detected else '?')

    print(f"\n  Original : {' '.join(phone_digits)}")
    print(f"  Decoded  : {' '.join(decoded_digits)}")
    correct_count = sum(a == b for a, b in zip(phone_digits, decoded_digits))
    accuracy = correct_count / len(phone_digits) * 100
    print(f"  Accuracy : {correct_count}/{len(phone_digits)}  ({accuracy:.1f}%)")

    # ── TEST 3: Noise robustness analysis ───────────────────────────────────
    test_noise_robustness(key='5', sample_rate=SAMPLE_RATE, trials=20)

    print("\n  All tests complete.")