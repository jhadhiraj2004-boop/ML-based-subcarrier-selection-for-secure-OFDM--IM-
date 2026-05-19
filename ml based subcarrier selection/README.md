ML-Based Subcarrier Selection for Secure OFDM-IM
Overview

This project presents a Machine Learning Assisted Secure OFDM with Index Modulation (OFDM-IM) system for improving reliability, spectral efficiency, and communication security in wireless networks.

The proposed system uses a Random Forest Machine Learning model to intelligently select the best subcarrier groups under varying channel conditions in a Rayleigh fading environment. The performance of the ML-assisted approach is compared with:

Conventional OFDM
Standard OFDM-IM
Selective OFDM-IM

The project demonstrates how machine learning can optimize subcarrier selection and reduce transmission errors in modern wireless communication systems.

Objectives
To implement OFDM with Index Modulation (OFDM-IM)
To improve communication reliability using Machine Learning
To reduce Packet Error Rate (PER)
To improve subcarrier utilization efficiency
To enhance secure and adaptive wireless transmission
To compare ML-assisted OFDM-IM with traditional methods
Key Features
QPSK Modulation and Demodulation
Rayleigh Fading Channel Model
Random Forest Based Intelligent Subcarrier Selection
Adaptive Group Selection
BER-Based Classification
Packet Error Rate (PER) Analysis
Reliability and Utilization Evaluation
Comparative Performance Visualization
Technologies Used
Technology	Purpose
Python	Main Programming Language
NumPy	Numerical Computation
Matplotlib	Performance Visualization
Scikit-learn	Machine Learning Model
Random Forest Classifier	Intelligent Subcarrier Selection
System Model

The communication system consists of:

Input Bit Generation
OFDM-IM Mapping
QPSK Modulation
Rayleigh Fading Channel
ML-Based Subcarrier Group Selection
Signal Detection and Demodulation
Performance Evaluation
Machine Learning Approach

A Random Forest Classifier is trained using channel statistics such as:

Mean Channel Gain
Minimum Gain
Maximum Gain
Variance
Gain Ratios
Signal-to-Noise Ratio (SNR)

The model predicts whether a subcarrier group will produce low BER transmission and selects the most reliable groups for communication.

Performance Metrics

The following metrics are evaluated:

1. Packet Error Rate (PER)

Measures the probability of packet transmission failure.

2. Outage Probability

Represents the probability of communication degradation below acceptable threshold.

3. Subcarrier Utilization

Evaluates efficient usage of available subcarriers.

4. Reliability

Measures successful transmission efficiency under different SNR conditions.

Simulation Parameters
Parameter	Value
Total Subcarriers	64
Subcarriers per Group	4
Active Subcarriers	2
Modulation Scheme	QPSK
Channel Model	Rayleigh Fading
ML Algorithm	Random Forest
SNR Range	0 dB to 20 dB
Frames Simulated	2000
Results

The simulation results show that the proposed ML-Assisted Secure OFDM-IM system:

Reduces Packet Error Rate
Improves reliability
Enhances subcarrier efficiency
Provides better adaptive communication performance
Outperforms conventional OFDM and standard OFDM-IM systems

The generated plots include:

PER vs SNR
Outage Probability vs SNR
Reliability vs SNR
Subcarrier Utilization vs SNR