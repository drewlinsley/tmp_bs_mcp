"""
Traditional EEG feature extraction for baseline comparison.

Computes standard clinical EEG features per channel, then averages across channels.
Features: 5 band powers, 3 Hjorth parameters, spectral ratios, entropy measures.
"""

import numpy as np
from scipy import signal
from typing import Optional


SRATE = 200  # Hz
BANDS = {
    'delta': (0.5, 4),
    'theta': (4, 8),
    'alpha': (8, 13),
    'beta': (13, 30),
    'gamma': (30, 45),
}


def compute_band_powers(data_1ch: np.ndarray, srate: int = SRATE) -> dict:
    """Compute relative band powers for one channel."""
    freqs, psd = signal.welch(data_1ch, fs=srate, nperseg=min(512, len(data_1ch)))
    total_power = np.sum(psd)
    if total_power < 1e-12:
        return {name: 0.0 for name in BANDS}
    powers = {}
    for name, (lo, hi) in BANDS.items():
        mask = (freqs >= lo) & (freqs < hi)
        powers[name] = float(np.sum(psd[mask]) / total_power)
    return powers


def compute_hjorth(data_1ch: np.ndarray) -> dict:
    """Compute Hjorth activity, mobility, complexity."""
    activity = float(np.var(data_1ch))
    d1 = np.diff(data_1ch)
    d2 = np.diff(d1)
    var_d1 = np.var(d1) if len(d1) > 0 else 1e-12
    var_d2 = np.var(d2) if len(d2) > 0 else 1e-12
    mobility = float(np.sqrt(var_d1 / max(activity, 1e-12)))
    complexity = float(np.sqrt(var_d2 / max(var_d1, 1e-12)) / max(mobility, 1e-12))
    return {'activity': activity, 'mobility': mobility, 'complexity': complexity}


def compute_spectral_ratios(band_powers: dict) -> dict:
    """Compute clinically relevant spectral ratios."""
    theta = band_powers.get('theta', 0)
    alpha = band_powers.get('alpha', 0)
    beta = band_powers.get('beta', 0)
    delta = band_powers.get('delta', 0)

    return {
        'theta_alpha_ratio': theta / max(alpha, 1e-8),
        'theta_beta_ratio': theta / max(beta, 1e-8),
        'delta_alpha_ratio': delta / max(alpha, 1e-8),
        'alpha_beta_ratio': alpha / max(beta, 1e-8),
    }


def compute_statistical_features(data_1ch: np.ndarray) -> dict:
    """Basic statistical features."""
    return {
        'mean': float(np.mean(data_1ch)),
        'std': float(np.std(data_1ch)),
        'skewness': float(_skewness(data_1ch)),
        'kurtosis': float(_kurtosis(data_1ch)),
        'peak_to_peak': float(np.ptp(data_1ch)),
        'zero_crossing_rate': float(_zero_crossing_rate(data_1ch)),
    }


def _skewness(x):
    m = np.mean(x)
    s = np.std(x)
    if s < 1e-12: return 0.0
    return np.mean(((x - m) / s) ** 3)


def _kurtosis(x):
    m = np.mean(x)
    s = np.std(x)
    if s < 1e-12: return 0.0
    return np.mean(((x - m) / s) ** 4) - 3


def _zero_crossing_rate(x):
    return np.sum(np.abs(np.diff(np.sign(x))) > 0) / max(len(x) - 1, 1)


def extract_features(eeg_data: np.ndarray, channel_mask: Optional[np.ndarray] = None,
                     srate: int = SRATE) -> np.ndarray:
    """
    Extract traditional EEG features from multi-channel data.

    Args:
        eeg_data: (n_channels, n_samples)
        channel_mask: (n_channels,) — 1 for active, 0 for padding
        srate: sample rate

    Returns:
        features: (n_features,) — concatenated per-channel features averaged across active channels
    """
    n_ch = eeg_data.shape[0]

    if channel_mask is None:
        channel_mask = np.ones(n_ch, dtype=np.float32)

    active_channels = np.where(channel_mask > 0.5)[0]
    if len(active_channels) == 0:
        active_channels = np.arange(min(n_ch, 19))

    all_features = []

    for ch in active_channels:
        x = eeg_data[ch]
        if np.std(x) < 1e-8:
            continue

        bands = compute_band_powers(x, srate)
        hjorth = compute_hjorth(x)
        ratios = compute_spectral_ratios(bands)
        stats = compute_statistical_features(x)

        ch_feats = []
        for name in ['delta', 'theta', 'alpha', 'beta', 'gamma']:
            ch_feats.append(bands[name])
        for name in ['activity', 'mobility', 'complexity']:
            ch_feats.append(hjorth[name])
        for name in ['theta_alpha_ratio', 'theta_beta_ratio', 'delta_alpha_ratio', 'alpha_beta_ratio']:
            ch_feats.append(ratios[name])
        for name in ['std', 'skewness', 'kurtosis', 'peak_to_peak', 'zero_crossing_rate']:
            ch_feats.append(stats[name])

        all_features.append(ch_feats)

    if not all_features:
        return np.zeros(14)  # 5 bands + 3 hjorth + 4 ratios + 5 stats - mean = 0

    # Average across channels
    mean_features = np.mean(all_features, axis=0)
    # Also add cross-channel std for each feature
    std_features = np.std(all_features, axis=0) if len(all_features) > 1 else np.zeros_like(mean_features)

    return np.concatenate([mean_features, std_features]).astype(np.float32)


# Feature names for interpretability
FEATURE_NAMES = []
for prefix in ['mean', 'std']:
    for name in ['delta', 'theta', 'alpha', 'beta', 'gamma',
                 'hjorth_activity', 'hjorth_mobility', 'hjorth_complexity',
                 'theta_alpha_ratio', 'theta_beta_ratio', 'delta_alpha_ratio', 'alpha_beta_ratio',
                 'std', 'skewness', 'kurtosis', 'peak_to_peak', 'zero_crossing_rate']:
        FEATURE_NAMES.append(f'{prefix}_{name}')
