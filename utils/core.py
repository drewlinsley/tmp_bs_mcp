from typing import Dict, List, Tuple, Optional
import numpy as np
from pathlib import Path

class EEGConfig:
    """Centralized configuration for all EEG processing"""
    SAMPLING_RATE = 200
    N_CHANNELS = 19  # Standard 10-20 system (all datasets padded to 19)
    N_STANDARD_CHANNELS = 19  # Same as N_CHANNELS
    # Updated for 2-minute segments with 160ms windows
    SEGMENT_LENGTH_MS = 120000  # 2 minutes
    SEGMENT_LENGTH_SAMPLES = 24000  # 120s @ 200Hz
    WINDOW_SIZE_MS = 160  # Doubled from 80ms
    WINDOW_SIZE_SAMPLES = 32  # 160ms @ 200Hz
    TOKENS_PER_WINDOW = 4  # Will be mean-pooled to 1
    STANDARD_CHANNELS = [
        'Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4',
        'P3', 'P4', 'O1', 'O2', 'F7', 'F8',
        'T3', 'T4', 'T5', 'T6', 'Fz', 'Cz', 'Pz'
    ]
    FILTER_LOW = 0.5
    FILTER_HIGH = 70

    # 2D coordinates for each channel on the scalp (10-20 system)
    # Normalized to approximately [-1, 1] range
    # y-axis: front (+) to back (-)
    # x-axis: left (-) to right (+)
    CHANNEL_COORDS = {
        # === Standard 10-20 (19 channels) ===
        # Frontal pole
        'Fp1': (-0.31, 0.95), 'Fp2': (0.31, 0.95),
        'Fpz': (0.0, 0.95),
        # Anterior frontal
        'AF7': (-0.59, 0.81), 'AF3': (-0.16, 0.81), 'AFz': (0.0, 0.73),
        'AF4': (0.16, 0.81), 'AF8': (0.59, 0.81),
        # Frontal
        'F7': (-0.81, 0.59), 'F5': (-0.59, 0.59), 'F3': (-0.39, 0.55),
        'F1': (-0.16, 0.52), 'Fz': (0.0, 0.52), 'F2': (0.16, 0.52),
        'F4': (0.39, 0.55), 'F6': (0.59, 0.59), 'F8': (0.81, 0.59),
        # Fronto-central
        'FT7': (-0.95, 0.31), 'FC5': (-0.69, 0.31), 'FC3': (-0.44, 0.28),
        'FC1': (-0.16, 0.26), 'FCz': (0.0, 0.26),
        'FC2': (0.16, 0.26), 'FC4': (0.44, 0.28), 'FC6': (0.69, 0.31), 'FT8': (0.95, 0.31),
        # Central/Temporal
        'T7': (-1.0, 0.0), 'T3': (-1.0, 0.0),  # T7=T3 alias
        'C5': (-0.69, 0.0), 'C3': (-0.5, 0.0), 'C1': (-0.25, 0.0),
        'Cz': (0.0, 0.0),
        'C2': (0.25, 0.0), 'C4': (0.5, 0.0), 'C6': (0.69, 0.0),
        'T8': (1.0, 0.0), 'T4': (1.0, 0.0),  # T8=T4 alias
        # Temporo-parietal
        'TP9': (-1.0, -0.31), 'TP7': (-0.95, -0.31),
        'CP5': (-0.69, -0.31), 'CP3': (-0.44, -0.28),
        'CP1': (-0.16, -0.26), 'CPz': (0.0, -0.26),
        'CP2': (0.16, -0.26), 'CP4': (0.44, -0.28),
        'CP6': (0.69, -0.31), 'TP8': (0.95, -0.31), 'TP10': (1.0, -0.31),
        # Parietal/Temporal
        'P7': (-0.81, -0.59), 'T5': (-0.81, -0.59),  # P7=T5 alias
        'P5': (-0.59, -0.59), 'P3': (-0.39, -0.55),
        'P1': (-0.16, -0.52), 'Pz': (0.0, -0.52), 'P2': (0.16, -0.52),
        'P4': (0.39, -0.55), 'P6': (0.59, -0.59),
        'P8': (0.81, -0.59), 'T6': (0.81, -0.59),  # P8=T6 alias
        # Parieto-occipital
        'PO7': (-0.59, -0.81), 'PO3': (-0.16, -0.81), 'POz': (0.0, -0.73),
        'PO4': (0.16, -0.81), 'PO8': (0.59, -0.81),
        # Occipital
        'O1': (-0.31, -0.95), 'Oz': (0.0, -0.95), 'O2': (0.31, -0.95),
        # Parieto-occipital lateral (far)
        'PO9': (-0.81, -0.81), 'PO10': (0.81, -0.81),
        # Fronto-temporal (far)
        'FT9': (-1.0, 0.31), 'FT10': (1.0, 0.31),
        # Inion
        'Iz': (0.0, -1.0),
        # Reference electrodes (mastoid)
        'A1': (-1.0, 0.0), 'A2': (1.0, 0.0),
        'M1': (-1.0, -0.05), 'M2': (1.0, -0.05),  # Mastoid alias
    }

    # Maximum channels in the extended 10-10 system (for padding)
    MAX_CHANNELS = 64

    # For backward compatibility, EXTENDED_CHANNELS is now the same as STANDARD_CHANNELS
    EXTENDED_CHANNELS = STANDARD_CHANNELS

    # Reference electrode types mapped to integer IDs for model conditioning
    REFERENCE_TYPES = {
        'A1-A2': 0,        # Linked mastoid (AD_EEG, DS004504)
        'FCz': 1,          # Vertex reference (PEARL)
        'average': 2,      # Average reference (CAUEEG, TD_BRAIN)
        'CMS/DRL': 3,      # BioSemi active reference (PARKINSON_UCSD)
        'unknown': 4,      # Unknown reference (ASZED)
        'Cz': 5,           # Central vertex reference
        'AFz': 6,          # Anterior frontal midline (READTBI BrainScope)
        'linked_mastoid': 0,  # Alias
        'fcz': 1,          # Alias (lowercase)
        'cms_drl': 3,      # Alias (underscore)
    }

    N_REFERENCE_TYPES = 7  # Number of unique reference types

def get_dataset_config(dataset_name: str) -> Dict:
    """Single source of truth for dataset configurations

    Recording condition metadata for model conditioning:
    - power_line_freq: 50 (Europe/Asia) or 60 (Americas)
    - reference: Original reference scheme before re-referencing
    - recording_condition: Default recording condition for this dataset
    """
    configs = {
        'AD_EEG': {
            'original_sr': 500,
            'format': 'eeglab',
            'notch': [50, 100],
            'reference': 'A1-A2',  # Mastoid reference
            'power_line_freq': 50,  # European dataset
            'recording_condition': 'eyes_closed'
        },
        'PEARL': {
            'original_sr': 1000,
            'format': 'brainvision',
            'notch': [60, 120],
            'reference': 'FCz',
            'power_line_freq': 60,  # Polish dataset uses 50Hz but recorded with US equipment
            'recording_condition': 'task'  # Various cognitive tasks
        },
        'TD_BRAIN': {
            'original_sr': None,  # Need to determine from data
            'format': 'csv',
            'notch': [60, 120],
            'reference': 'average',
            'power_line_freq': 60,  # US dataset
            'recording_condition': 'mixed'  # Eyes open and closed
        },
        'CAUEEG': {
            'original_sr': 200,
            'format': 'edf',
            'notch': [60, 120],
            'reference': 'average',
            'power_line_freq': 60,  # Korean dataset (60Hz)
            'recording_condition': 'clinical'  # Clinical EEG with photic stim
        },
        'PARKINSON_UCSD': {
            'original_sr': 512,  # BioSemi BDF at 512 Hz
            'format': 'bdf',  # BioSemi format
            'notch': [60, 120],
            'reference': 'CMS/DRL',  # BioSemi active reference
            'power_line_freq': 60,  # US dataset
            'recording_condition': 'eyes_closed'  # Resting state
        },
        'ASZED': {
            'original_sr': 200,  # Already at target rate
            'format': 'edf',
            'notch': [50, 100],  # European/African dataset
            'reference': 'unknown',
            'power_line_freq': 50,  # European/African recording sites
            'recording_condition': 'clinical'  # Clinical EEG protocol
        },
        'READTBI': {
            'original_sr': 1000,  # BrainScope sampling rate (verified from .reeg header)
            'format': 'reeg',  # BrainScope proprietary binary format
            'notch': [50, 60, 100, 120],  # Universal notch
            'reference': 'AFz',  # Hardware reference electrode (all channels referenced to AFz)
            'power_line_freq': 60,  # US recordings
            'recording_condition': 'clinical',  # TBI assessment
            'channels': ['Fp1', 'Fp2', 'F7', 'F8'],  # 4 usable EEG channels (A1/A2 are ears, Fpz is impedance, AFz is reference)
            'n_channels': 4,  # Variable channel count
        },
        'DS004504': {
            'original_sr': 500,  # OpenNeuro AD/FTD dataset
            'format': 'eeglab',
            'notch': [50, 100],  # European dataset
            'reference': 'A1-A2',  # Linked ears reference
            'power_line_freq': 50,  # European dataset
            'recording_condition': 'eyes_closed'
        },
        'DORTMUND': {
            'original_sr': 500,  # BrainAmp 64-channel (Dortmund Vital Study, ds005385)
            'format': 'edf',
            'notch': [50, 100],  # European dataset (Germany)
            'reference': 'FCz',  # FCz online reference
            'power_line_freq': 50,  # European 50Hz
            'recording_condition': 'mixed',  # Eyes open and closed
        },
        'LEMON': {
            'original_sr': 2500,  # BrainVision 62-ch (MPI Leipzig, ds000221)
            'format': 'brainvision',
            'notch': [50, 100],  # European dataset (Germany)
            'reference': 'FCz',  # BrainVision default
            'power_line_freq': 50,
            'recording_condition': 'mixed',  # Alternating EO/EC blocks
        },
        'DEPRESSION': {
            'original_sr': 500,  # Neuroscan 64-ch (ds003478)
            'format': 'eeglab',
            'notch': [60, 120],  # US dataset
            'reference': 'Cz',  # Between Cz and CPz (mapped to Cz in REFERENCE_TYPES)
            'power_line_freq': 60,
            'recording_condition': 'resting',
        },
        'SRM': {
            'original_sr': 1024,  # BioSemi 64-ch (ds003775)
            'format': 'edf',
            'notch': [50, 100],  # Netherlands dataset
            'reference': 'average',  # Already average-referenced
            'power_line_freq': 50,
            'recording_condition': 'eyes_closed',
        },
        'EEGMMIDB': {
            'original_sr': 160,  # PhysioNet 64-ch motor movement/imagery
            'format': 'edf',
            'notch': [60, 120],  # US dataset
            'reference': 'unknown',
            'power_line_freq': 60,
            'recording_condition': 'mixed',  # Rest + motor tasks
        },
    }
    if dataset_name not in configs:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    return configs[dataset_name]

def get_channel_mapping(dataset_name: str) -> Dict[str, str]:
    """Get channel mapping for each dataset to standard 19 channels"""
    mappings = {
        'AD_EEG': {
            'Fp1': 'Fp1', 'Fp2': 'Fp2', 'F3': 'F3', 'F4': 'F4',
            'C3': 'C3', 'C4': 'C4', 'P3': 'P3', 'P4': 'P4',
            'O1': 'O1', 'O2': 'O2', 'F7': 'F7', 'F8': 'F8',
            'T3': 'T3', 'T4': 'T4', 'T5': 'T5', 'T6': 'T6',
            'Fz': 'Fz', 'Cz': 'Cz', 'Pz': 'Pz'
        },
        'PEARL': {  # PEARL uses modern naming (T7/T8/P7/P8)
            'Fp1': 'Fp1', 'Fp2': 'Fp2', 'F3': 'F3', 'F4': 'F4',
            'C3': 'C3', 'C4': 'C4', 'P3': 'P3', 'P4': 'P4',
            'O1': 'O1', 'O2': 'O2', 'F7': 'F7', 'F8': 'F8',
            'T3': 'T7', 'T4': 'T8', 'T5': 'P7', 'T6': 'P8',
            'Fz': 'Fz', 'Cz': 'Cz', 'Pz': 'Pz'
        },
        'TD_BRAIN': {  # Modern naming convention
            'Fp1': 'Fp1', 'Fp2': 'Fp2', 'F3': 'F3', 'F4': 'F4',
            'C3': 'C3', 'C4': 'C4', 'P3': 'P3', 'P4': 'P4',
            'O1': 'O1', 'O2': 'O2', 'F7': 'F7', 'F8': 'F8',
            'T3': 'T7', 'T4': 'T8', 'T5': 'P7', 'T6': 'P8',
            'Fz': 'Fz', 'Cz': 'Cz', 'Pz': 'Pz'
        },
        'CAUEEG': {  # Remove -AVG suffix
            'Fp1': 'Fp1-AVG', 'Fp2': 'Fp2-AVG', 'F3': 'F3-AVG', 'F4': 'F4-AVG',
            'C3': 'C3-AVG', 'C4': 'C4-AVG', 'P3': 'P3-AVG', 'P4': 'P4-AVG',
            'O1': 'O1-AVG', 'O2': 'O2-AVG', 'F7': 'F7-AVG', 'F8': 'F8-AVG',
            'T3': 'T3-AVG', 'T4': 'T4-AVG', 'T5': 'T5-AVG', 'T6': 'T6-AVG',
            'Fz': 'FZ-AVG', 'Cz': 'CZ-AVG', 'Pz': 'PZ-AVG'
        },
        'PARKINSON_UCSD': {  # BioSemi 32-ch, uses modern naming (T7/T8/P7/P8)
            'Fp1': 'Fp1', 'Fp2': 'Fp2', 'F3': 'F3', 'F4': 'F4',
            'C3': 'C3', 'C4': 'C4', 'P3': 'P3', 'P4': 'P4',
            'O1': 'O1', 'O2': 'O2', 'F7': 'F7', 'F8': 'F8',
            'T3': 'T7', 'T4': 'T8', 'T5': 'P7', 'T6': 'P8',  # Modern temporal naming
            'Fz': 'Fz', 'Cz': 'Cz', 'Pz': 'Pz'
        },
        'ASZED': {  # EDF format with [N] suffix
            'Fp1': 'Fp1[1]', 'Fp2': 'Fp2[2]', 'F3': 'F3[3]', 'F4': 'F4[4]',
            'C3': 'C3[5]', 'C4': 'C4[6]', 'P3': 'P3[7]', 'P4': 'P4[8]',
            'O1': 'O1[9]', 'O2': 'O2[10]', 'F7': 'F7[11]', 'F8': 'F8[12]',
            'T3': 'T3[13]', 'T4': 'T4[14]', 'T5': 'T5[15]', 'T6': 'T6[16]',
            'Fz': 'Fz[17]', 'Cz': 'Cz[19]', 'Pz': 'Pz[18]'  # Note: Cz is [19], Pz is [18]
        },
        'READTBI': {  # BrainScope 4 usable EEG channels (referenced to AFz)
            'Fp1': 'Fp1', 'Fp2': 'Fp2', 'F7': 'F7', 'F8': 'F8',
        },
        'DS004504': {  # OpenNeuro AD/FTD dataset, same montage as AD_EEG
            'Fp1': 'Fp1', 'Fp2': 'Fp2', 'F3': 'F3', 'F4': 'F4',
            'C3': 'C3', 'C4': 'C4', 'P3': 'P3', 'P4': 'P4',
            'O1': 'O1', 'O2': 'O2', 'F7': 'F7', 'F8': 'F8',
            'T3': 'T3', 'T4': 'T4', 'T5': 'T5', 'T6': 'T6',
            'Fz': 'Fz', 'Cz': 'Cz', 'Pz': 'Pz'
        },
        'DORTMUND': {  # BrainAmp 64-ch, modern naming, FCz reference — maps 19 standard
            'Fp1': 'Fp1', 'Fp2': 'Fp2', 'F3': 'F3', 'F4': 'F4',
            'C3': 'C3', 'C4': 'C4', 'P3': 'P3', 'P4': 'P4',
            'O1': 'O1', 'O2': 'O2', 'F7': 'F7', 'F8': 'F8',
            'T3': 'T7', 'T4': 'T8', 'T5': 'P7', 'T6': 'P8',
            'Fz': 'Fz', 'Cz': 'Cz', 'Pz': 'Pz'
        }
    }
    if dataset_name not in mappings:
        raise ValueError(f"No channel mapping for dataset: {dataset_name}")
    return mappings[dataset_name]


def get_dataset_channels(dataset_name: str) -> List[str]:
    """Get the list of channels for a dataset (may be fewer than 19 for some datasets)"""
    config = get_dataset_config(dataset_name)
    if 'channels' in config:
        return config['channels']
    return EEGConfig.STANDARD_CHANNELS  # Default to full 19 channels


def create_channel_mask(dataset_channels: List[str], all_channels: List[str] = None) -> np.ndarray:
    """Create binary mask indicating which channels are present.

    Args:
        dataset_channels: List of channel names present in the dataset
        all_channels: Full list of possible channels (defaults to EXTENDED_CHANNELS)

    Returns:
        Binary mask array where 1 = channel present, 0 = channel absent
    """
    if all_channels is None:
        all_channels = EEGConfig.EXTENDED_CHANNELS

    mask = np.zeros(len(all_channels), dtype=np.float32)
    for ch in dataset_channels:
        if ch in all_channels:
            mask[all_channels.index(ch)] = 1.0
    return mask

