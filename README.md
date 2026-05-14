# DTMF Tone Generator and Decoder using Goertzel Algorithm

## Project Overview

This project implements a complete DTMF (Dual Tone Multi Frequency) signal generation and decoding system using Python and Digital Signal Processing techniques.

The system:
- Generates DTMF tones for telephone keypad inputs
- Adds Gaussian noise to simulate real-world telephone conditions
- Detects DTMF frequencies using the Goertzel Algorithm
- Decodes the pressed key from detected frequencies
- Visualizes both time-domain and frequency-domain behavior

This project demonstrates practical concepts in:
- Digital Signal Processing (DSP)
- Communication Systems
- Frequency Analysis
- Signal Detection
- Noise Robustness

---

## What is DTMF?

DTMF (Dual Tone Multi Frequency) is the signaling method used in telephone systems.

Each keypad button produces:
- One low-frequency tone (row frequency)
- One high-frequency tone (column frequency)

Example:

| Key | Frequencies |
|------|-------------|
| 5 | 770 Hz + 1336 Hz |
| 9 | 852 Hz + 1477 Hz |
| 0 | 941 Hz + 1336 Hz |

The receiver detects these two frequencies and determines which key was pressed.

---

## Why Goertzel Algorithm?

Instead of computing a full FFT, this project uses the Goertzel Algorithm.

Advantages:
- Efficient for detecting specific known frequencies
- Lower computational complexity
- Widely used in real DTMF decoders

The algorithm computes signal energy at target frequencies only.

---

## Features

- DTMF tone generation
- Dual-tone sinusoidal signal synthesis
- Gaussian noise simulation
- Goertzel-based frequency detection
- Keypad decoding
- Time-domain signal visualization
- Frequency-domain power analysis
- Noise robustness testing
- Phone-number sequence decoding

---

## Technologies Used

- Python
- NumPy
- Matplotlib
- SciPy

---

## Project Structure

```text
DTMF_Project/
│
├── dtmf_decoder.py
├── README.md
├── requirements.txt
│
├── outputs/
│   └── dtmf_analysis_key_5.png