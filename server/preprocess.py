"""
EEG file loading and preprocessing for the MCP server.

Handles: EDF/BDF (clinical), H5 (internal), SET (EEGLAB).
Outputs: (eeg_tensor, channel_mask, channel_coords, metadata).
"""

import numpy as np
import h5py
from pathlib import Path
from typing import Tuple, Dict, Optional

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.core import EEGConfig

SUPPORTED_EXTENSIONS = {'.edf', '.bdf', '.h5', '.set'}
TARGET_SRATE = 200  # Hz — model's native rate
MAX_CHANNELS = 64

# Standard 10-20 channel names (common aliases)
CHANNEL_ALIASES = {
    'T7': 'T3', 'T8': 'T4', 'P7': 'T5', 'P8': 'T6',
    'FP1': 'Fp1', 'FP2': 'Fp2', 'FZ': 'Fz', 'CZ': 'Cz',
    'PZ': 'Pz', 'OZ': 'Oz',
}


def _robust_zscore(data: np.ndarray) -> np.ndarray:
    """Robust z-score normalization per channel (matching v5 pipeline)."""
    for ch in range(data.shape[0]):
        x = data[ch]
        median = np.median(x)
        mad = np.median(np.abs(x - median))
        scale = max(mad * 1.4826, 1e-8)  # MAD to pseudo-std
        data[ch] = (x - median) / scale
    return data


def _map_channels_to_coords(ch_names):
    """Map channel names to (x, y) scalp coordinates."""
    coords = np.zeros((len(ch_names), 2), dtype=np.float32)
    mask = np.zeros(len(ch_names), dtype=np.float32)

    for i, ch in enumerate(ch_names):
        # Try direct match, then alias
        name = ch.strip()
        if name in EEGConfig.CHANNEL_COORDS:
            coords[i] = EEGConfig.CHANNEL_COORDS[name]
            mask[i] = 1.0
        elif CHANNEL_ALIASES.get(name, name) in EEGConfig.CHANNEL_COORDS:
            coords[i] = EEGConfig.CHANNEL_COORDS[CHANNEL_ALIASES[name]]
            mask[i] = 1.0

    return coords, mask


def preprocess_edf(filepath: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    """Load and preprocess EDF/BDF file."""
    import mne
    raw = mne.io.read_raw(str(filepath), preload=True, verbose=False)

    # Pick only EEG channels
    eeg_picks = mne.pick_types(raw.info, eeg=True, exclude='bads')
    if len(eeg_picks) == 0:
        raise ValueError("No EEG channels found in file")
    raw.pick(eeg_picks)

    # Resample to 200 Hz
    if raw.info['sfreq'] != TARGET_SRATE:
        raw.resample(TARGET_SRATE, verbose=False)

    # Get data and channel names
    data = raw.get_data()  # (n_channels, n_samples)
    ch_names = raw.ch_names

    # Check units — MNE returns SI (volts). Convert to microvolts.
    # MNE FIFF unit code 107 = volts
    for ch_info in raw.info['chs']:
        if ch_info.get('unit', 0) == 107:  # FIFF_UNIT_V
            data *= 1e6  # V → µV
            break

    # Robust z-score
    data = _robust_zscore(data)

    # Map channels to coordinates
    coords, mask = _map_channels_to_coords(ch_names)

    # Pad to max_channels if needed
    n_ch = data.shape[0]
    if n_ch < MAX_CHANNELS:
        data = np.pad(data, ((0, MAX_CHANNELS - n_ch), (0, 0)))
        coords = np.pad(coords, ((0, MAX_CHANNELS - n_ch), (0, 0)))
        mask = np.pad(mask, (0, MAX_CHANNELS - n_ch))
    elif n_ch > MAX_CHANNELS:
        data = data[:MAX_CHANNELS]
        coords = coords[:MAX_CHANNELS]
        mask = mask[:MAX_CHANNELS]

    metadata = {
        'n_channels': min(n_ch, MAX_CHANNELS),
        'n_samples': data.shape[1],
        'duration_s': data.shape[1] / TARGET_SRATE,
        'srate': TARGET_SRATE,
        'channel_names': ch_names[:MAX_CHANNELS],
        'source_format': filepath.suffix.lower(),
        'filename': filepath.name,
    }

    return data.astype(np.float32), mask, coords, metadata


def _detect_dataset_from_h5(filepath: Path, f) -> Tuple[str, str]:
    """Detect dataset name and recording state from H5 file attributes."""
    # Check H5 attrs
    dataset = 'unknown'
    rec_state = 'resting eyes closed'

    if 'metadata' in f and 'dataset' in f['metadata'].attrs:
        dataset = f['metadata'].attrs['dataset']
    elif 'dataset' in f.attrs:
        dataset = f.attrs['dataset']

    # Infer from filename/path
    fname = filepath.name.lower()
    path_str = str(filepath).lower()
    if dataset == 'unknown':
        for ds in ['AD_EEG', 'CAUEEG', 'DS004504', 'PEARL', 'TD_BRAIN',
                    'READTBI', 'DORTMUND', 'PARKINSON_UCSD', 'DEPRESSION', 'SRM', 'LEMON']:
            if ds.lower() in path_str:
                dataset = ds
                break

    # Infer recording state
    if 'eyesopen' in fname or 'eyes_open' in fname or 'resteo' in fname:
        rec_state = 'resting eyes open'
    elif 'msit' in fname:
        rec_state = 'MSIT task'
    elif 'sternberg' in fname:
        rec_state = 'Sternberg task'
    elif dataset == 'READTBI':
        rec_state = 'clinical assessment'

    return dataset, rec_state


def preprocess_h5(filepath: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    """Load preprocessed H5 file (our internal format)."""
    with h5py.File(filepath, 'r') as f:
        segments = f['eeg/segments'][:]
        ch_names = [x.decode() if isinstance(x, bytes) else x for x in f['eeg/channel_names'][:]]
        file_coords = f['eeg/channel_coords'][:] if 'eeg/channel_coords' in f else None
        file_mask = f['channel_mask'][:] if 'channel_mask' in f else None
        dataset, rec_state = _detect_dataset_from_h5(filepath, f)

    # Stitch segments
    STRIDE = 12000
    if segments.shape[0] == 1:
        data = segments[0]
    else:
        parts = [segments[i, :, :STRIDE] for i in range(segments.shape[0] - 1)]
        parts.append(segments[-1])
        data = np.concatenate(parts, axis=1)

    n_ch = data.shape[0]

    # Channel coords
    if file_coords is not None:
        coords = np.zeros((MAX_CHANNELS, 2), dtype=np.float32)
        coords[:min(n_ch, MAX_CHANNELS)] = file_coords[:MAX_CHANNELS]
    else:
        coords, _ = _map_channels_to_coords(ch_names)
        if n_ch < MAX_CHANNELS:
            coords = np.pad(coords, ((0, MAX_CHANNELS - n_ch), (0, 0)))

    # Channel mask
    if file_mask is not None:
        mask = np.zeros(MAX_CHANNELS, dtype=np.float32)
        mask[:min(len(file_mask), MAX_CHANNELS)] = file_mask[:MAX_CHANNELS]
    else:
        mask = np.zeros(MAX_CHANNELS, dtype=np.float32)
        mask[:n_ch] = 1.0

    # Pad data
    if n_ch < MAX_CHANNELS:
        data = np.pad(data, ((0, MAX_CHANNELS - n_ch), (0, 0)))
    elif n_ch > MAX_CHANNELS:
        data = data[:MAX_CHANNELS]

    metadata = {
        'n_channels': min(n_ch, MAX_CHANNELS),
        'n_samples': data.shape[1],
        'duration_s': data.shape[1] / TARGET_SRATE,
        'srate': TARGET_SRATE,
        'channel_names': ch_names[:MAX_CHANNELS],
        'source_format': '.h5',
        'filename': filepath.name,
        'dataset': dataset,
        'recording_state': rec_state,
    }

    return data.astype(np.float32), mask, coords, metadata


def preprocess_eeg(filepath: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    """
    Load and preprocess an EEG file.

    Returns:
        eeg_data: (max_channels, n_samples) float32
        channel_mask: (max_channels,) float32, 1=present 0=padding
        channel_coords: (max_channels, 2) float32, (x, y) scalp positions
        metadata: dict with recording info
    """
    filepath = Path(filepath)
    ext = filepath.suffix.lower()

    if ext in ('.edf', '.bdf', '.set'):
        return preprocess_edf(filepath)
    elif ext == '.h5':
        return preprocess_h5(filepath)
    else:
        raise ValueError(f"Unsupported format: {ext}. Supported: {SUPPORTED_EXTENSIONS}")
