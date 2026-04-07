"""Safe version of EEG pretrain dataset that handles H5PY multiprocessing issues"""

import torch
from torch.utils.data import Dataset, DataLoader
import h5py
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
import warnings

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.core import EEGConfig, get_dataset_config


# Dataset to reference type mapping (for 2D spatial RoPE conditioning)
# These match the reference types defined in EEGConfig.REFERENCE_TYPES
DATASET_REFERENCE_TYPES = {
    'AD_EEG': 'A1-A2',          # Linked mastoid reference
    'CAUEEG': 'average',         # Average reference
    'PEARL': 'FCz',              # Vertex reference
    'TD_BRAIN': 'average',       # Average reference
    'ASZED': 'unknown',          # Unknown reference
    'DS004504': 'A1-A2',         # Linked ears (same as mastoid)
    'PARKINSON_UCSD': 'CMS/DRL', # BioSemi active reference
    'READTBI': 'AFz',             # AFz hardware reference (BrainScope)
    'DORTMUND': 'FCz',             # FCz reference (ds005385, Dortmund Vital Study)
    'LEMON': 'FCz',                # BrainVision default FCz reference (ds000221, MPI Leipzig)
    'DEPRESSION': 'Cz',            # Between Cz and CPz (ds003478)
    'SRM': 'average',              # Already average-referenced (ds003775)
    'EEGMMIDB': 'unknown',         # Not specified (PhysioNet motor movement)
}

# Patients excluded due to degenerate VQ-VAE token sequences (near-constant output).
# These recordings produce extremely low-diversity tokenizations, suggesting
# severe artifacts or near-flat EEG signals.
EXCLUDED_PATIENTS = {
    'sub-063_task-eyesclosed_eeg.h5',   # AD_EEG/DS004504 — 3 unique tokens
    'sub-pd16_ses-on_task-rest_eeg.h5',  # PARKINSON_UCSD — 3 unique tokens
    'sub-086_task-eyesclosed_eeg.h5',   # AD_EEG/DS004504 — 5 unique tokens
    'sub-hc4_ses-hc_task-rest_eeg.h5',   # PARKINSON_UCSD — 5 unique tokens
    'sub-032_task-eyesclosed_eeg.h5',   # AD_EEG/DS004504 — 7 unique tokens
    '00813.h5',                          # CAUEEG — 7 unique tokens
}

# Dataset to channel configuration mapping
# Datasets with fewer than 19 channels will have channel masks
DATASET_CHANNELS = {
    'AD_EEG': EEGConfig.STANDARD_CHANNELS,
    'CAUEEG': EEGConfig.STANDARD_CHANNELS,
    'PEARL': EEGConfig.STANDARD_CHANNELS,
    'TD_BRAIN': EEGConfig.STANDARD_CHANNELS,
    'ASZED': EEGConfig.STANDARD_CHANNELS,
    'DS004504': EEGConfig.STANDARD_CHANNELS,
    'PARKINSON_UCSD': EEGConfig.STANDARD_CHANNELS,
    'READTBI': ['Fp1', 'Fp2', 'F7', 'F8'],  # BrainScope 4-channel frontal montage (AFz is hardware reference)
    'DORTMUND': EEGConfig.STANDARD_CHANNELS,  # 64-ch subsampled to 19 standard
}


def get_reference_type_id(dataset: str) -> int:
    """Get the reference type ID for a dataset."""
    ref_name = DATASET_REFERENCE_TYPES.get(dataset, 'unknown')
    return EEGConfig.REFERENCE_TYPES.get(ref_name, EEGConfig.REFERENCE_TYPES['unknown'])


def get_dataset_channel_mask(dataset: str, max_channels: int = 19) -> np.ndarray:
    """Create channel mask for a dataset.

    Args:
        dataset: Dataset name
        max_channels: Maximum number of channels (default 19, standard 10-20 system)

    Returns:
        Binary mask array where 1 = channel present, 0 = channel absent
    """
    dataset_channels = DATASET_CHANNELS.get(dataset, EEGConfig.STANDARD_CHANNELS)
    all_channels = EEGConfig.STANDARD_CHANNELS

    mask = np.zeros(max_channels, dtype=np.float32)
    for ch in dataset_channels:
        if ch in all_channels:
            idx = all_channels.index(ch)
            if idx < max_channels:
                mask[idx] = 1.0

    return mask


def get_channel_indices(dataset: str) -> List[int]:
    """Get indices of channels present in a dataset.

    Args:
        dataset: Dataset name

    Returns:
        List of channel indices in STANDARD_CHANNELS that are present
    """
    dataset_channels = DATASET_CHANNELS.get(dataset, EEGConfig.STANDARD_CHANNELS)
    all_channels = EEGConfig.STANDARD_CHANNELS
    indices = []
    for ch in dataset_channels:
        if ch in all_channels:
            indices.append(all_channels.index(ch))
    return indices


# Condition description templates for each (dataset, recording_state) combination
# Label-orthogonal: NO diagnosis/disease info — only recording setup (protocol, headset, reference, channels, power line)
CONDITION_DESCRIPTIONS = {
    # AD_EEG — linked mastoid (A1-A2) reference, 500Hz, European 50Hz power line
    ('AD_EEG', 'resting eyes closed'): "Resting state EEG with eyes closed. 19-channel clinical EEG system, linked mastoid reference, European 50Hz power line.",
    ('AD_EEG', 'resting eyes open'): "Resting state EEG with eyes open. 19-channel clinical EEG system, linked mastoid reference, European 50Hz power line.",
    ('AD_EEG', 'unknown'): "Resting state EEG recording. 19-channel clinical EEG system, linked mastoid reference, European 50Hz power line.",

    # CAUEEG — average reference, 200Hz, 60Hz power line
    ('CAUEEG', 'resting eyes closed'): "Clinical resting state EEG with eyes closed. 19-channel clinical EEG system, average reference, 60Hz power line.",
    ('CAUEEG', 'resting eyes open'): "Clinical resting state EEG with eyes open. 19-channel clinical EEG system, average reference, 60Hz power line.",
    ('CAUEEG', 'unknown'): "Clinical EEG recording. 19-channel clinical EEG system, average reference, 60Hz power line.",

    # PEARL — FCz reference, 1000Hz, 60Hz power line
    ('PEARL', 'MSIT task'): "EEG during Multi-Source Interference Task. 19-channel research EEG system, FCz vertex reference, 60Hz power line.",
    ('PEARL', 'Sternberg task'): "EEG during Sternberg working memory task. 19-channel research EEG system, FCz vertex reference, 60Hz power line.",
    ('PEARL', 'resting'): "Resting state EEG. 19-channel research EEG system, FCz vertex reference, 60Hz power line.",
    ('PEARL', 'unknown'): "EEG during cognitive task. 19-channel research EEG system, FCz vertex reference, 60Hz power line.",

    # TD_BRAIN — average reference, variable Hz, 60Hz power line
    ('TD_BRAIN', 'resting eyes closed'): "Resting state EEG with eyes closed. 19-channel research EEG system, average reference, 60Hz power line.",
    ('TD_BRAIN', 'resting eyes open'): "Resting state EEG with eyes open. 19-channel research EEG system, average reference, 60Hz power line.",
    ('TD_BRAIN', 'unknown'): "Resting state EEG recording. 19-channel research EEG system, average reference, 60Hz power line.",

    # ASZED — unknown reference, 200Hz, European 50Hz power line
    ('ASZED', 'phase1'): "Resting state baseline EEG. 19-channel clinical EEG system, unknown reference, European 50Hz power line.",
    ('ASZED', 'phase3'): "Auditory steady-state response EEG. 19-channel clinical EEG system, unknown reference, European 50Hz power line.",
    ('ASZED', 'unknown'): "Clinical EEG recording. 19-channel clinical EEG system, unknown reference, European 50Hz power line.",

    # DS004504 — linked ears reference, 500Hz, European 50Hz power line
    ('DS004504', 'resting eyes closed'): "Resting state EEG with eyes closed. 19-channel clinical EEG system, linked ears reference, European 50Hz power line.",
    ('DS004504', 'unknown'): "Resting state EEG recording. 19-channel clinical EEG system, linked ears reference, European 50Hz power line.",

    # PARKINSON_UCSD — CMS/DRL active reference (BioSemi), 512Hz, 60Hz power line
    ('PARKINSON_UCSD', 'resting eyes closed'): "Resting state EEG with eyes closed. 19-channel research EEG system, BioSemi active CMS/DRL reference, 60Hz power line.",
    ('PARKINSON_UCSD', 'unknown'): "Resting state EEG recording. 19-channel research EEG system, BioSemi active CMS/DRL reference, 60Hz power line.",

    # READTBI — AFz hardware reference, 4 frontal channels, 60Hz power line
    ('READTBI', 'clinical assessment'): "Clinical resting state EEG. 4-channel frontal montage (Fp1, Fp2, F7, F8), portable BrainScope device, AFz hardware reference, 60Hz power line.",
    ('READTBI', 'unknown'): "Clinical EEG recording. 4-channel frontal montage (Fp1, Fp2, F7, F8), portable BrainScope device, AFz hardware reference, 60Hz power line.",

    # DORTMUND — FCz reference, 64-channel BrainAmp, European 50Hz power line
    ('DORTMUND', 'resting eyes closed'): "Resting state EEG with eyes closed. 64-channel research EEG system (BrainAmp), FCz reference, European 50Hz power line.",
    ('DORTMUND', 'resting eyes open'): "Resting state EEG with eyes open. 64-channel research EEG system (BrainAmp), FCz reference, European 50Hz power line.",
    ('DORTMUND', 'unknown'): "Resting state EEG recording. 64-channel research EEG system (BrainAmp), FCz reference, European 50Hz power line.",

    # LEMON — FCz reference, 62-channel BrainVision, European 50Hz power line
    ('LEMON', 'resting eyes closed'): "Resting state EEG with eyes closed. 62-channel research EEG system (BrainVision actiCAP), FCz reference, European 50Hz power line.",
    ('LEMON', 'resting eyes open'): "Resting state EEG with eyes open. 62-channel research EEG system (BrainVision actiCAP), FCz reference, European 50Hz power line.",
    ('LEMON', 'unknown'): "Resting state EEG recording. 62-channel research EEG system (BrainVision actiCAP), FCz reference, European 50Hz power line.",

    # DEPRESSION — Cz/CPz reference, 64-channel Neuroscan, US 60Hz power line
    ('DEPRESSION', 'resting'): "Resting state EEG recording. 64-channel research EEG system (Neuroscan Synamps2), Cz/CPz reference, 60Hz power line.",
    ('DEPRESSION', 'unknown'): "Resting state EEG recording. 64-channel research EEG system (Neuroscan Synamps2), Cz/CPz reference, 60Hz power line.",

    # SRM — average reference, 64-channel BioSemi, European 50Hz power line
    ('SRM', 'resting eyes closed'): "Resting state EEG with eyes closed. 64-channel research EEG system (BioSemi ActiveTwo), average reference, European 50Hz power line.",
    ('SRM', 'unknown'): "Resting state EEG recording. 64-channel research EEG system (BioSemi ActiveTwo), average reference, European 50Hz power line.",

    # EEGMMIDB — unknown reference, 64-channel, US 60Hz power line
    ('EEGMMIDB', 'resting eyes open'): "Resting state EEG with eyes open. 64-channel EEG system, 60Hz power line.",
    ('EEGMMIDB', 'resting eyes closed'): "Resting state EEG with eyes closed. 64-channel EEG system, 60Hz power line.",
    ('EEGMMIDB', 'unknown'): "EEG recording. 64-channel EEG system, 60Hz power line.",
}

# Default descriptions when no specific match found
# Label-orthogonal: only recording setup info
DEFAULT_CONDITION_DESCRIPTIONS = {
    'AD_EEG': "Resting state EEG recording. 19-channel clinical EEG system, linked mastoid reference, European 50Hz power line.",
    'CAUEEG': "Clinical EEG recording. 19-channel clinical EEG system, average reference, 60Hz power line.",
    'PEARL': "EEG during cognitive task. 19-channel research EEG system, FCz vertex reference, 60Hz power line.",
    'TD_BRAIN': "Resting state EEG recording. 19-channel research EEG system, average reference, 60Hz power line.",
    'ASZED': "Clinical EEG recording. 19-channel clinical EEG system, unknown reference, European 50Hz power line.",
    'DS004504': "Resting state EEG recording. 19-channel clinical EEG system, linked ears reference, European 50Hz power line.",
    'PARKINSON_UCSD': "Resting state EEG recording. 19-channel research EEG system, BioSemi active CMS/DRL reference, 60Hz power line.",
    'READTBI': "Clinical EEG recording. 4-channel frontal montage (Fp1, Fp2, F7, F8), portable BrainScope device, AFz hardware reference, 60Hz power line.",
    'DORTMUND': "Resting state EEG recording. 64-channel research EEG system (BrainAmp), FCz reference, European 50Hz power line.",
    'LEMON': "Resting state EEG recording. 62-channel research EEG system (BrainVision actiCAP), FCz reference, European 50Hz power line.",
    'DEPRESSION': "Resting state EEG recording. 64-channel research EEG system (Neuroscan Synamps2), Cz/CPz reference, 60Hz power line.",
    'SRM': "Resting state EEG recording. 64-channel research EEG system (BioSemi ActiveTwo), average reference, European 50Hz power line.",
    'EEGMMIDB': "EEG recording. 64-channel EEG system, 60Hz power line.",
}


def get_condition_description(dataset: str, recording_state: str) -> str:
    """Get natural language description of the recording condition."""
    # Try exact match first
    key = (dataset, recording_state)
    if key in CONDITION_DESCRIPTIONS:
        return CONDITION_DESCRIPTIONS[key]

    # Try with 'unknown' state
    key_unknown = (dataset, 'unknown')
    if key_unknown in CONDITION_DESCRIPTIONS:
        return CONDITION_DESCRIPTIONS[key_unknown]

    # Fall back to dataset default
    if dataset in DEFAULT_CONDITION_DESCRIPTIONS:
        return DEFAULT_CONDITION_DESCRIPTIONS[dataset]

    return "EEG recording"


class EEGPretrainDatasetSafe(Dataset):
    """Dataset for EEG pretraining with safe H5 file handling for multi-GPU
    
    This version opens H5 files on demand in each worker process to avoid
    file handle corruption issues with multiprocessing.
    """
    
    def __init__(
        self,
        data_dir: Path,
        split: str = 'train',
        datasets: List[str] = ['CAUEEG', 'PEARL', 'TD_BRAIN'],
        max_length: int = 24000,  # 2 minutes @ 200Hz
        segment_length: int = 24000,  # Length of each preprocessed segment
        include_eyes_state: bool = True,
        splits_file: Optional[Path] = None,
        patch_size: int = 32,
        max_channels: int = 19,
    ):
        """
        Args:
            data_dir: Root directory containing processed datasets
            split: 'train', 'val', or 'test'
            datasets: List of datasets to include
            max_length: Maximum sequence length in samples (can exceed segment_length
                        to concatenate consecutive segments for longer context)
            segment_length: Length of each preprocessed segment in the H5 files
            include_eyes_state: Whether to include eyes open/closed info
            splits_file: Optional path to custom splits JSON file (for scaling experiments)
            max_channels: Maximum number of channels (default 19; set to 64 for v6 variable-channel)
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.datasets = datasets
        self.max_length = max_length
        self.segment_length = segment_length
        self.include_eyes_state = include_eyes_state
        self.patch_size = patch_size
        self.max_channels = max_channels

        # How many consecutive segments to concatenate per item
        self.n_concat = max(1, max_length // segment_length)

        # Load split information (use custom file if provided)
        if splits_file is None:
            splits_file = self.data_dir.parent / 'splits' / 'enhanced_splits.json'
        with open(splits_file, 'r') as f:
            self.splits = json.load(f)

        # Collect all segments from all files for this split
        # Each entry: (file_path, start_seg_idx, n_available_segs, dataset)
        self.segments_info = []

        n_excluded = 0
        for dataset in datasets:
            if split in self.splits and dataset in self.splits[split]:
                files = self.splits[split][dataset]
                for file_path in files:
                    # Skip patients with degenerate recordings
                    if Path(file_path).name in EXCLUDED_PATIENTS:
                        n_excluded += 1
                        continue
                    # Construct full path: data_dir / dataset / filename
                    h5_path = self.data_dir / dataset / file_path
                    if h5_path.exists():
                        # Briefly open to count segments
                        with h5py.File(h5_path, 'r') as f:
                            n_segments = f['eeg/segments'].shape[0]
                            # Stride by n_concat to create non-overlapping groups
                            for seg_idx in range(0, n_segments, self.n_concat):
                                n_avail = min(self.n_concat, n_segments - seg_idx)
                                self.segments_info.append((h5_path, seg_idx, n_avail, dataset))
                    else:
                        warnings.warn(f"File not found: {h5_path}")

        n_datasets = len(set([s[3] for s in self.segments_info]))
        ctx_sec = max_length / 200
        excluded_msg = f", {n_excluded} patients excluded" if n_excluded > 0 else ""
        print(f"EEG Pretrain Dataset Safe ({split}): {len(self.segments_info)} items from {n_datasets} datasets "
              f"(concat={self.n_concat} segs, {ctx_sec:.0f}s context{excluded_msg})")
        
    def __len__(self):
        return len(self.segments_info)
    
    def __getitem__(self, idx) -> Dict[str, torch.Tensor]:
        file_path, start_seg_idx, n_avail, dataset = self.segments_info[idx]

        # Open file fresh each time - safer for multiprocessing
        with h5py.File(file_path, 'r') as f:
            # Load and concatenate consecutive segments
            segments = []
            for i in range(n_avail):
                seg = f['eeg/segments'][start_seg_idx + i][:]
                segments.append(seg)
            eeg_data = np.concatenate(segments, axis=-1)  # (C, n_avail * segment_length)

            # Load channel info from H5 (v6 has channel_coords; v5 does not)
            has_v6_coords = 'eeg/channel_coords' in f
            if has_v6_coords:
                file_channel_coords = f['eeg/channel_coords'][:]  # (n_ch, 2)
            else:
                file_channel_coords = None
            file_channel_names = [
                x.decode() if isinstance(x, bytes) else x
                for x in f['eeg/channel_names'][:]
            ]
            # Read file-level channel mask (for v5 data where padding is baked in)
            if 'channel_mask' in f:
                file_channel_mask = f['channel_mask'][:]
            else:
                file_channel_mask = None

            # Get detailed recording state
            recording_state = self._extract_recording_state(f, dataset)

        n_native_channels = eeg_data.shape[0]

        # NaN guard: replace NaN with 0 and zero out affected channels
        nan_channels = None
        if np.isnan(eeg_data).any():
            nan_channels = np.isnan(eeg_data).any(axis=-1)  # (C,)
            eeg_data = np.nan_to_num(eeg_data, nan=0.0)

        # Keep simple eyes_state for backward compatibility
        eyes_state = 'unknown'
        if 'closed' in recording_state.lower():
            eyes_state = 'closed'
        elif 'open' in recording_state.lower():
            eyes_state = 'open'

        # Convert to tensor with memory optimization
        real_length = min(eeg_data.shape[1], self.max_length)
        if eeg_data.shape[1] > self.max_length:
            eeg_data = eeg_data[:, :self.max_length]

        # Pad/truncate to max_channels
        max_ch = self.max_channels
        if n_native_channels > max_ch:
            eeg_data = eeg_data[:max_ch, :]
            n_native_channels = max_ch
        elif n_native_channels < max_ch:
            pad_channels = max_ch - n_native_channels
            eeg_data = np.pad(eeg_data, ((0, pad_channels), (0, 0)),
                              mode='constant', constant_values=0)

        # Convert numpy array to torch tensor
        eeg_tensor = torch.from_numpy(eeg_data.astype(np.float32))

        # Pad time dimension if needed
        if eeg_tensor.shape[1] < self.max_length:
            padding = self.max_length - eeg_tensor.shape[1]
            eeg_tensor = torch.nn.functional.pad(eeg_tensor, (0, padding), 'constant', 0)
        eeg_tensor = eeg_tensor.float()

        # Track real vs zero-padded patches for loss masking
        n_real_patches = real_length // self.patch_size

        # Get condition description for this sample
        condition_description = get_condition_description(dataset, recording_state)

        # Get reference type ID for 2D spatial RoPE conditioning
        reference_type_id = get_reference_type_id(dataset)
        reference_name = DATASET_REFERENCE_TYPES.get(dataset, 'unknown')

        # Build channel mask: 1 for real channels, 0 for padding
        channel_mask = np.zeros(max_ch, dtype=np.float32)
        if max_ch == 19:
            # Legacy 19-channel mode: use dataset-level mask
            channel_mask = get_dataset_channel_mask(dataset, max_channels=19)
        elif file_channel_mask is not None:
            # Use file-level mask (handles v5 data where some channels are zero-padded)
            n_copy = min(len(file_channel_mask), max_ch)
            channel_mask[:n_copy] = file_channel_mask[:n_copy]
        else:
            # v6 data: first n_native_channels are real (no padding in H5)
            channel_mask[:n_native_channels] = 1.0

        # Build channel coords (max_ch, 2) — only populate for active channels
        coords = np.zeros((max_ch, 2), dtype=np.float32)
        if file_channel_coords is not None:
            # v6: coords from H5, masked by channel_mask
            n_copy = min(n_native_channels, file_channel_coords.shape[0], max_ch)
            for i in range(n_copy):
                if channel_mask[i] > 0.5:
                    coords[i] = file_channel_coords[i]
        else:
            # v5: look up coords from channel names, masked by channel_mask
            aliases = {'T7': 'T3', 'T8': 'T4', 'P7': 'T5', 'P8': 'T6'}
            for i, ch in enumerate(file_channel_names[:min(n_native_channels, max_ch)]):
                if channel_mask[i] < 0.5:
                    continue
                if ch in EEGConfig.CHANNEL_COORDS:
                    coords[i] = EEGConfig.CHANNEL_COORDS[ch]
                else:
                    alias = aliases.get(ch, ch)
                    if alias in EEGConfig.CHANNEL_COORDS:
                        coords[i] = EEGConfig.CHANNEL_COORDS[alias]

        channel_indices = list(range(n_native_channels))

        # Zero out channel mask for any channels that had NaN data
        if nan_channels is not None:
            # nan_channels is boolean (n_native_channels,) — only index within valid range
            n_valid = min(len(nan_channels), max_ch)
            for i in range(n_valid):
                if nan_channels[i]:
                    channel_mask[i] = 0

        # Feature targets are computed on-the-fly during training (not precomputed)
        n_target_patches = self.max_length // self.patch_size - 1
        n_feat_dim = max_ch * 9
        feature_targets = torch.zeros(n_target_patches, n_feat_dim, dtype=torch.float32)

        return {
            'eeg': eeg_tensor,  # Shape: (max_channels, max_length)
            'eyes_state': eyes_state,
            'recording_state': recording_state,
            'condition_description': condition_description,
            'dataset': dataset,
            'file_path': str(file_path),
            'reference_type_id': reference_type_id,
            'reference_name': reference_name,
            'channel_mask': torch.from_numpy(channel_mask),  # Shape: (max_channels,)
            'channel_coords': torch.from_numpy(coords),  # Shape: (max_channels, 2)
            'channel_indices': channel_indices,
            'feature_targets': feature_targets,  # Shape: (N-1, max_channels*9)
            'n_real_patches': n_real_patches,
        }
    
    def _extract_recording_state(self, f: h5py.File, dataset: str) -> str:
        """Extract detailed recording state from HDF5 file based on dataset
        
        Returns detailed states like:
        - 'resting eyes closed'
        - 'resting eyes open'
        - 'MSIT task'
        - 'Sternberg task'
        - 'unknown'
        """
        # Default state
        state = 'unknown'
        
        try:
            if dataset == 'AD_EEG':
                # AD_EEG has eyes_closed attribute
                if 'eyes_closed' in f.attrs:
                    state = 'resting eyes closed' if f.attrs['eyes_closed'] else 'resting eyes open'
                    
            elif dataset == 'CAUEEG':
                # CAUEEG clinical EEG — check attrs, default to clinical recording
                if 'recording_type' in f.attrs:
                    state = f.attrs['recording_type']
                elif 'eyes_state' in f.attrs:
                    state = f'resting eyes {f.attrs["eyes_state"]}'
                else:
                    state = 'resting eyes closed'  # CAUEEG default: clinical resting EEG
                    
            elif dataset == 'PEARL':
                # PEARL has task information in filename
                file_name = Path(f.filename).stem
                if 'rest' in file_name:
                    state = 'resting'
                elif 'msit' in file_name:
                    state = 'MSIT task'
                elif 'sternberg' in file_name:
                    state = 'Sternberg task'
                    
            elif dataset == 'TD_BRAIN':
                # TD_BRAIN has EC/EO in filename
                file_name = Path(f.filename).stem
                if 'restEC' in file_name:
                    state = 'resting eyes closed'
                elif 'restEO' in file_name:
                    state = 'resting eyes open'

            elif dataset == 'READTBI':
                state = 'clinical assessment'

            elif dataset == 'ASZED':
                # ASZED filenames: patient_100_s1_phase1.h5, patient_100_s2_phase3.h5
                file_name = Path(f.filename).stem
                if 'phase1' in file_name:
                    state = 'phase1'
                elif 'phase3' in file_name:
                    state = 'phase3'

            elif dataset == 'DS004504':
                # All DS004504 recordings are resting state eyes closed
                state = 'resting eyes closed'

            elif dataset == 'PARKINSON_UCSD':
                # All recordings are resting state eyes closed
                state = 'resting eyes closed'

            elif dataset == 'DORTMUND':
                file_name = Path(f.filename).stem
                if 'EyesClosed' in file_name:
                    state = 'resting eyes closed'
                elif 'EyesOpen' in file_name:
                    state = 'resting eyes open'

            elif dataset == 'LEMON':
                state = 'resting eyes closed'  # Alternating EC/EO blocks, default to EC

            elif dataset == 'DEPRESSION':
                state = 'resting'

            elif dataset == 'SRM':
                state = 'resting eyes closed'

            elif dataset == 'EEGMMIDB':
                file_name = Path(f.filename).stem
                if 'R01' in file_name:
                    state = 'resting eyes open'
                elif 'R02' in file_name:
                    state = 'resting eyes closed'

        except Exception as e:
            # If any error, just use unknown
            pass
            
        return state


def collate_batch_eeg(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """Collate function that stacks EEG data properly"""
    eeg_data = torch.stack([item['eeg'] for item in batch])

    # Convert lists to tensors/lists as appropriate
    eyes_states = [item['eyes_state'] for item in batch]
    recording_states = [item['recording_state'] for item in batch]
    condition_descriptions = [item['condition_description'] for item in batch]
    datasets = [item['dataset'] for item in batch]
    file_paths = [item['file_path'] for item in batch]

    # Reference type IDs as tensor for 2D spatial RoPE
    reference_type_ids = torch.tensor(
        [item['reference_type_id'] for item in batch],
        dtype=torch.long
    )
    reference_names = [item['reference_name'] for item in batch]

    # Channel masks for variable channel support
    channel_masks = torch.stack([item['channel_mask'] for item in batch])
    channel_indices_list = [item['channel_indices'] for item in batch]

    # Channel coordinates for variable spatial RoPE
    channel_coords = torch.stack([item['channel_coords'] for item in batch])

    # Precomputed feature targets
    feature_targets = torch.stack([item['feature_targets'] for item in batch])

    # Number of real (non-padded) patches per sample for loss masking
    n_real_patches = torch.tensor(
        [item['n_real_patches'] for item in batch],
        dtype=torch.long
    )

    return {
        'eeg': eeg_data,  # Shape: (batch_size, max_channels, T)
        'eyes_state': eyes_states,
        'recording_state': recording_states,
        'condition_description': condition_descriptions,
        'dataset': datasets,
        'file_path': file_paths,
        'reference_type_ids': reference_type_ids,  # Shape: (batch_size,)
        'reference_names': reference_names,
        'channel_mask': channel_masks,  # Shape: (batch_size, max_channels)
        'channel_coords': channel_coords,  # Shape: (batch_size, max_channels, 2)
        'channel_indices': channel_indices_list,
        'feature_targets': feature_targets,  # Shape: (batch_size, N-1, max_channels*9)
        'n_real_patches': n_real_patches,
    }


def worker_init_fn(worker_id):
    """Initialize worker with proper random seed and H5PY settings"""
    import numpy as np
    import random
    import torch
    
    # Set random seeds for reproducibility
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    
    # Configure H5PY for better performance
    import h5py
    # Use latest file format for better performance
    h5py.get_config().track_order = False


def create_safe_pretrain_dataloader(
    data_dir: Path,
    split: str = 'train',
    batch_size: int = 8,
    num_workers: int = 4,
    shuffle: bool = True,
    datasets: List[str] = ['CAUEEG', 'PEARL', 'TD_BRAIN'],
    pin_memory: bool = True,
    prefetch_factor: int = 2,
    persistent_workers: bool = True,
    max_length: int = 24000,
    segment_length: int = 24000,
    include_eyes_state: bool = True,
    splits_file: Optional[Path] = None,
    patch_size: int = 32,
    max_channels: int = 19,
) -> DataLoader:
    """Create a safe dataloader for pretraining that handles multiprocessing correctly"""

    # Use the safe dataset
    dataset = EEGPretrainDatasetSafe(
        data_dir=data_dir,
        split=split,
        datasets=datasets,
        max_length=max_length,
        segment_length=segment_length,
        include_eyes_state=include_eyes_state,
        splits_file=splits_file,
        patch_size=patch_size,
        max_channels=max_channels,
    )
    
    # For distributed training, use 0 workers to avoid issues
    if num_workers > 0:
        print(f"Note: Using {num_workers} workers. If you encounter H5PY errors, try setting num_workers=0")
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_batch_eeg,
        pin_memory=pin_memory,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        persistent_workers=persistent_workers and num_workers > 0,
        drop_last=(split == 'train'),  # Drop last batch in training to avoid issues with small batches
        worker_init_fn=worker_init_fn  # Add worker initialization
    )
    
    return dataloader