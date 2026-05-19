"""
ML-Assisted OFDM-IM System Simulation
------------------------------------

This project evaluates the performance of:
1. Conventional OFDM
2. OFDM with Index Modulation (OFDM-IM)
3. Selective OFDM-IM
4. Machine Learning Assisted OFDM-IM

Performance Metrics:
- Packet Error Rate (PER)
- Outage Probability
- Reliability
- Subcarrier Utilization

Channel Model:
- Rayleigh Fading Channel

Modulation:
- QPSK

Machine Learning Model:
- Random Forest Classifier

Author: Dhiraj Jha
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from itertools import combinations


# ============================================================
# Simulation Parameters
# ============================================================

TOTAL_SUBCARRIERS = 64
SUBCARRIERS_PER_GROUP = 4
ACTIVE_SUBCARRIERS = 2

NUM_GROUPS = TOTAL_SUBCARRIERS // SUBCARRIERS_PER_GROUP

MODULATION_ORDER = 4
BITS_PER_SYMBOL = int(np.log2(MODULATION_ORDER))

SNR_DB_RANGE = np.arange(0, 22, 2)

MAX_FRAMES = 2000
FRAME_SIZE = 20
SELECTION_RATIO = 0.75

# Seed for reproducible results
np.random.seed(42)


# ============================================================
# Index Modulation Configuration
# ============================================================

all_index_combinations = np.array(
    list(combinations(range(SUBCARRIERS_PER_GROUP),
                      ACTIVE_SUBCARRIERS))
)

index_bits = int(np.floor(np.log2(len(all_index_combinations))))

valid_index_combinations = all_index_combinations[:2 ** index_bits]

selected_index_patterns = valid_index_combinations[
    np.random.permutation(len(valid_index_combinations))
]


# ============================================================
# QPSK Modulation Functions
# ============================================================

def qpsk_modulate(bits):
    """
    Perform QPSK modulation.

    Parameters:
        bits (ndarray): Input binary bits

    Returns:
        ndarray: Complex QPSK symbols
    """

    return (
        (2 * bits[0::2] - 1) +
        1j * (2 * bits[1::2] - 1)
    ) / np.sqrt(2)


def qpsk_demodulate(symbols):
    """
    Perform QPSK demodulation.

    Parameters:
        symbols (ndarray): Received complex symbols

    Returns:
        ndarray: Demodulated binary bits
    """

    bits = np.zeros(2 * len(symbols), dtype=int)

    bits[0::2] = np.real(symbols) > 0
    bits[1::2] = np.imag(symbols) > 0

    return bits


# ============================================================
# Utility Functions
# ============================================================

def binary_to_integer(binary_bits):
    """
    Convert binary array into integer.

    Parameters:
        binary_bits (ndarray): Binary input array

    Returns:
        int: Decimal equivalent
    """

    decimal_value = 0

    for bit in binary_bits:
        decimal_value = (decimal_value << 1) | int(bit)

    return decimal_value


def generate_rayleigh_channel(size):
    """
    Generate Rayleigh fading channel.

    Parameters:
        size (int): Channel size

    Returns:
        ndarray: Complex channel coefficients
    """

    return (
        np.random.randn(size) +
        1j * np.random.randn(size)
    ) / np.sqrt(2)


# ============================================================
# Machine Learning Model Training
# ============================================================

def train_machine_learning_model():
    """
    Train Random Forest model for intelligent
    subcarrier group selection.

    Returns:
        RandomForestClassifier: Trained ML model
    """

    training_features = []
    training_labels = []

    print("Training ML model...")

    for _ in range(2000):

        channel = generate_rayleigh_channel(TOTAL_SUBCARRIERS)

        random_snr_db = np.random.randint(0, 20)
        noise_variance = 1 / (10 ** (random_snr_db / 10))

        for group_index in range(NUM_GROUPS):

            start = group_index * SUBCARRIERS_PER_GROUP
            end = start + SUBCARRIERS_PER_GROUP

            group_channel = channel[start:end]

            channel_gains = np.abs(group_channel) ** 2

            feature_vector = [
                np.mean(channel_gains),
                np.min(channel_gains),
                np.max(channel_gains),
                np.var(channel_gains),
                np.max(channel_gains) / np.mean(channel_gains),
                np.min(channel_gains) / np.mean(channel_gains),
                random_snr_db
            ]

            random_bits = np.random.randint(
                0,
                2,
                ACTIVE_SUBCARRIERS * BITS_PER_SYMBOL
            )

            active_pattern = selected_index_patterns[
                np.random.randint(len(selected_index_patterns))
            ]

            transmitted_signal = np.zeros(
                SUBCARRIERS_PER_GROUP,
                dtype=complex
            )

            transmitted_signal[active_pattern] = qpsk_modulate(random_bits)

            noise = np.sqrt(noise_variance / 2) * (
                np.random.randn(SUBCARRIERS_PER_GROUP) +
                1j * np.random.randn(SUBCARRIERS_PER_GROUP)
            )

            received_signal = (
                group_channel * transmitted_signal + noise
            ) / group_channel

            demodulated_bits = qpsk_demodulate(
                received_signal[active_pattern]
            )

            bit_error_rate = np.mean(
                random_bits != demodulated_bits
            )

            label = 1 if bit_error_rate < 0.2 else 0

            training_features.append(feature_vector)
            training_labels.append(label)

    model = RandomForestClassifier(n_estimators=80)

    model.fit(
        np.array(training_features),
        np.array(training_labels)
    )

    print("ML model training completed.\n")

    return model


# ============================================================
# OFDM-IM Transmission Simulation
# ============================================================

def simulate_ofdm_im_transmission(
    input_bits,
    selected_groups,
    channel,
    noise_variance
):
    """
    Simulate OFDM-IM transmission and detection.

    Parameters:
        input_bits (ndarray): Input binary stream
        selected_groups (ndarray): Active group indices
        channel (ndarray): Channel coefficients
        noise_variance (float): Noise variance

    Returns:
        tuple:
            bit_errors,
            frame_errors,
            correctly_received_bits,
            total_received_bits
    """

    transmitted_signal = np.zeros(
        TOTAL_SUBCARRIERS,
        dtype=complex
    )

    bit_pointer = 0

    block_size = (
        index_bits +
        ACTIVE_SUBCARRIERS * BITS_PER_SYMBOL
    )

    # -------------------------------
    # Transmitter
    # -------------------------------

    for group in selected_groups:

        if bit_pointer + block_size > len(input_bits):
            break

        current_block = input_bits[
            bit_pointer:bit_pointer + block_size
        ]

        index_value = binary_to_integer(
            current_block[:index_bits]
        )

        active_subcarriers = selected_index_patterns[index_value]

        modulated_symbols = qpsk_modulate(
            current_block[index_bits:]
        )

        transmitted_signal[
            group * SUBCARRIERS_PER_GROUP +
            active_subcarriers
        ] = modulated_symbols

        bit_pointer += block_size

    # -------------------------------
    # Channel + Noise
    # -------------------------------

    noise = np.sqrt(noise_variance / 2) * (
        np.random.randn(TOTAL_SUBCARRIERS) +
        1j * np.random.randn(TOTAL_SUBCARRIERS)
    )

    equalized_signal = (
        channel * transmitted_signal + noise
    ) / channel

    # -------------------------------
    # Receiver
    # -------------------------------

    bit_pointer = 0

    total_bit_errors = 0
    total_frame_errors = 0

    correct_bits = 0
    total_bits = 0

    for group in selected_groups:

        if bit_pointer + block_size > len(input_bits):
            break

        received_group = equalized_signal[
            group * SUBCARRIERS_PER_GROUP:
            (group + 1) * SUBCARRIERS_PER_GROUP
        ]

        minimum_metric = 1e9

        for candidate_pattern in selected_index_patterns:

            candidate_symbols = received_group[candidate_pattern]

            demodulated_candidate_bits = qpsk_demodulate(
                candidate_symbols
            )

            reconstructed_signal = np.zeros(
                SUBCARRIERS_PER_GROUP,
                dtype=complex
            )

            reconstructed_signal[candidate_pattern] = qpsk_modulate(
                demodulated_candidate_bits
            )

            euclidean_distance = np.sum(
                np.abs(received_group - reconstructed_signal) ** 2
            )

            if euclidean_distance < minimum_metric:

                minimum_metric = euclidean_distance

                detected_bits = demodulated_candidate_bits

        original_bits = input_bits[
            bit_pointer + index_bits:
            bit_pointer + block_size
        ]

        bit_errors = np.sum(
            original_bits != detected_bits
        )

        total_bit_errors += bit_errors

        if bit_errors > 0:
            total_frame_errors += 1

        correct_bits += np.sum(
            original_bits == detected_bits
        )

        total_bits += len(original_bits)

        bit_pointer += block_size

    return (
        total_bit_errors,
        total_frame_errors,
        correct_bits,
        total_bits
    )


# ============================================================
# Plotting Function
# ============================================================

def plot_performance_metric(
    data_dictionary,
    title,
    y_label,
    logarithmic_scale=False
):
    """
    Plot simulation performance metrics.
    """

    plt.figure(figsize=(8, 5))

    for system_name, metric_values in data_dictionary.items():

        if logarithmic_scale:
            plt.semilogy(
                SNR_DB_RANGE,
                metric_values,
                label=system_name
            )
        else:
            plt.plot(
                SNR_DB_RANGE,
                metric_values,
                label=system_name
            )

    plt.xlabel("SNR (dB)")
    plt.ylabel(y_label)

    plt.title(title)

    plt.legend()

    plt.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()

    plt.show()


# ============================================================
# Main Simulation
# ============================================================

def main():

    ml_model = train_machine_learning_model()

    performance_metrics = {
        metric: {
            system: []
            for system in ['OFDM', 'IM', 'SEC', 'ML']
        }
        for metric in ['PER', 'OUTAGE', 'UTILIZATION', 'RELIABILITY']
    }

    ml_gain_values = []

    print("Starting simulation...\n")

    for snr_db in SNR_DB_RANGE:

        print(f"Processing SNR = {snr_db} dB")

        snr_linear = 10 ** (snr_db / 10)

        noise_variance = 1 / snr_linear

        statistics = {
            mode: {
                'bit_errors': 0,
                'frame_errors': 0,
                'total_frames': 0,
                'correct_bits': 0,
                'total_bits': 0
            }
            for mode in ['IM', 'SEC', 'ML']
        }

        total_transmitted_bits = 0

        for _ in range(MAX_FRAMES):

            channel = generate_rayleigh_channel(
                TOTAL_SUBCARRIERS
            )

            average_group_gains = np.array([
                np.mean(
                    np.abs(
                        channel[
                            i * SUBCARRIERS_PER_GROUP:
                            (i + 1) * SUBCARRIERS_PER_GROUP
                        ]
                    ) ** 2
                )
                for i in range(NUM_GROUPS)
            ])

            sorted_group_indices = np.argsort(
                average_group_gains
            )[::-1]

            active_group_count = int(
                SELECTION_RATIO * NUM_GROUPS
            )

            selected_im_groups = np.arange(NUM_GROUPS)

            selected_sec_groups = sorted_group_indices[
                :active_group_count
            ]

            # -----------------------------------
            # ML-Based Group Selection
            # -----------------------------------

            feature_vectors = []

            for group_index in range(NUM_GROUPS):

                group_channel = np.abs(
                    channel[
                        group_index * SUBCARRIERS_PER_GROUP:
                        (group_index + 1) * SUBCARRIERS_PER_GROUP
                    ]
                ) ** 2

                feature_vectors.append([
                    np.mean(group_channel),
                    np.min(group_channel),
                    np.max(group_channel),
                    np.var(group_channel),
                    np.max(group_channel) / np.mean(group_channel),
                    np.min(group_channel) / np.mean(group_channel),
                    snr_db
                ])

            prediction_probabilities = ml_model.predict_proba(
                np.array(feature_vectors)
            )[:, 1]

            selected_ml_groups = np.argsort(
                prediction_probabilities
            )[::-1][:active_group_count]

            maximum_groups = max(
                len(selected_im_groups),
                len(selected_sec_groups),
                len(selected_ml_groups)
            )

            transmitted_bits = np.random.randint(
                0,
                2,
                maximum_groups * (
                    index_bits +
                    ACTIVE_SUBCARRIERS * BITS_PER_SYMBOL
                )
            )

            simulation_modes = {
                'IM': selected_im_groups,
                'SEC': selected_sec_groups,
                'ML': selected_ml_groups
            }

            for mode_name, selected_groups in simulation_modes.items():

                (
                    bit_errors,
                    frame_errors,
                    correct_bits,
                    total_bits
                ) = simulate_ofdm_im_transmission(
                    transmitted_bits,
                    selected_groups,
                    channel,
                    noise_variance
                )

                statistics[mode_name]['bit_errors'] += bit_errors
                statistics[mode_name]['frame_errors'] += frame_errors
                statistics[mode_name]['total_frames'] += len(selected_groups)
                statistics[mode_name]['correct_bits'] += correct_bits
                statistics[mode_name]['total_bits'] += total_bits

            total_transmitted_bits += len(transmitted_bits)

        # ----------------------------------------------------
        # Conventional OFDM Baseline
        # ----------------------------------------------------

        theoretical_ber = 0.5 * (
            1 - np.sqrt(snr_linear / (1 + snr_linear))
        )

        performance_metrics['PER']['OFDM'].append(
            1 - (1 - theoretical_ber) ** FRAME_SIZE
        )

        performance_metrics['OUTAGE']['OFDM'].append(
            1 - (1 - theoretical_ber) ** FRAME_SIZE
        )

        performance_metrics['UTILIZATION']['OFDM'].append(
            1 - theoretical_ber
        )

        performance_metrics['RELIABILITY']['OFDM'].append(
            1 - theoretical_ber
        )

        # ----------------------------------------------------
        # OFDM-IM Variants
        # ----------------------------------------------------

        for mode_name in ['IM', 'SEC', 'ML']:

            measured_ber = (
                statistics[mode_name]['bit_errors']
                / total_transmitted_bits
            )

            packet_error_rate = (
                statistics[mode_name]['frame_errors']
                / statistics[mode_name]['total_frames']
            )

            performance_metrics['PER'][mode_name].append(
                packet_error_rate
            )

            performance_metrics['OUTAGE'][mode_name].append(
                packet_error_rate
            )

            performance_metrics['UTILIZATION'][mode_name].append(
                statistics[mode_name]['correct_bits']
                / statistics[mode_name]['total_bits']
            )

            active_ratio = (
                1 if mode_name == 'IM'
                else SELECTION_RATIO
            )

            performance_metrics['RELIABILITY'][mode_name].append(
                (1 - measured_ber) / active_ratio
            )

        selective_ber = (
            statistics['SEC']['bit_errors']
            / total_transmitted_bits
        )

        ml_ber = (
            statistics['ML']['bit_errors']
            / total_transmitted_bits
        )

        gain_db = 10 * np.log10(
            (selective_ber + 1e-9)
            / (ml_ber + 1e-9)
        )

        ml_gain_values.append(gain_db)

        print(f"SNR {snr_db} dB completed.\n")

    # ========================================================
    # Generate Performance Plots
    # ========================================================

    plot_performance_metric(
        performance_metrics['PER'],
        "Packet Error Rate vs SNR",
        "Packet Error Rate",
        logarithmic_scale=True
    )

    plot_performance_metric(
        performance_metrics['OUTAGE'],
        "Outage Probability vs SNR",
        "Outage Probability",
        logarithmic_scale=True
    )

    plot_performance_metric(
        performance_metrics['UTILIZATION'],
        "Subcarrier Utilization vs SNR",
        "Utilization"
    )

    plot_performance_metric(
        performance_metrics['RELIABILITY'],
        "Reliability vs Resource Tradeoff",
        "Efficiency"
    )

    print("Simulation completed successfully.")


# ============================================================
# Program Entry Point
# ============================================================

if __name__ == "__main__":
    main()