#!/usr/bin/env python3
"""
Evaluate EEG Encoder v3 using downstream classification and regression.

Classification: classification_v3 splits + tdbrain_downstream splits
Regression: regression_v2 splits
Classifiers: XGBoost + TabPFN
Regressors: XGBoost + Ridge
"""

import sys
import re
import csv
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import defaultdict

import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset
import numpy as np
import xgboost as xgb
from tabpfn import TabPFNClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, roc_auc_score, f1_score,
    mean_absolute_error, r2_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from scipy.stats import pearsonr
from tqdm import tqdm
import h5py

sys.path.insert(0, str(Path(__file__).parent.parent))
from models.eeg_encoder_v3 import EEGEncoderV3
from data.eeg_pretrain_dataset_safe import (
    get_dataset_channel_mask,
    get_reference_type_id,
    get_condition_description,
    DATASET_REFERENCE_TYPES,
)
try:
    from scripts.train_vqvae import VQVAE, VectorQuantizer
except ImportError:
    VQVAE = None

# Datasets excluded from all evaluation
EXCLUDED_DATASETS = {'ASZED'}


# ── Helpers ───────────────────────────────────────────────────────────────

def extract_patient_id(filepath: str) -> str:
    """Extract patient-level ID from a file path for aggregation.

    Examples:
      .../ASZED/patient_108_s1_phase1.h5  → patient_108
      .../CAUEEG/patient_00018.h5         → patient_00018
      .../READTBI/110800044AR1_..._201504151548.h5 → 110800044AR1
      .../AD_EEG/patient_001.h5           → patient_001
      .../DS004504/patient_001.h5         → patient_001
    """
    fname = Path(filepath).stem  # drop .h5
    # ASZED: patient_NNN_sN_phaseN
    m = re.match(r'(patient_\d+)_s\d+', fname)
    if m:
        return m.group(1)
    # READTBI: SITE_SUBJECT_DATETIME
    m = re.match(r'(\d{9}AR\d)_', fname)
    if m:
        return m.group(1)
    # TD_BRAIN: patient_NNNNNNN_restEC/restEO
    m = re.match(r'(patient_\d+)_rest', fname)
    if m:
        return m.group(1)
    # Default: full stem (works for CAUEEG patient_00018, AD_EEG patient_001, etc.)
    return fname


def extract_dataset_from_path(filepath: str) -> str:
    """Extract dataset name from file path.

    Expects paths like:
      data/processed_v3_minimal/CAUEEG/patient_00018.h5 → CAUEEG
      data/processed_v3_minimal/READTBI/110800044AR1_...h5 → READTBI
    """
    parts = Path(filepath).parts
    for i, part in enumerate(parts):
        if part in ('processed_v3_minimal', 'processed_v4', 'processed_v5'):
            if i + 1 < len(parts):
                return parts[i + 1]
    # Fallback: parent directory name
    return Path(filepath).parent.name


def extract_recording_state(filepath: str, dataset: str) -> str:
    """Extract recording state from filename, matching training dataset logic."""
    fname = Path(filepath).stem
    if dataset == 'AD_EEG':
        return 'unknown'  # Would need H5 attrs; use default
    elif dataset == 'CAUEEG':
        return 'unknown'
    elif dataset == 'PEARL':
        if 'rest' in fname:
            return 'resting'
        elif 'msit' in fname:
            return 'MSIT task'
        elif 'sternberg' in fname:
            return 'Sternberg task'
        return 'unknown'
    elif dataset == 'TD_BRAIN':
        if 'restEC' in fname:
            return 'resting eyes closed'
        elif 'restEO' in fname:
            return 'resting eyes open'
        return 'unknown'
    elif dataset == 'READTBI':
        return 'clinical assessment'
    elif dataset == 'DS004504':
        return 'resting eyes closed'
    elif dataset == 'PARKINSON_UCSD':
        return 'resting eyes closed'
    return 'unknown'


# ── Dataset ──────────────────────────────────────────────────────────────

class ClassificationDataset(Dataset):
    """Loads EEG segments from v3 split file paths."""

    def __init__(
        self,
        file_paths: List[str],
        label: int,
        max_length: int = 48000,
        n_channels: int = 19,
    ):
        self.max_length = max_length
        self.n_channels = n_channels
        # (h5_path, seg_idx, patient_id, label, dataset, recording_state)
        self.segments_info = []

        for rel_path in file_paths:
            h5_path = Path(rel_path)
            if not h5_path.exists():
                print(f"Warning: File not found: {h5_path}")
                continue
            patient_id = extract_patient_id(rel_path)
            dataset = extract_dataset_from_path(rel_path)
            recording_state = extract_recording_state(rel_path, dataset)
            try:
                with h5py.File(h5_path, 'r') as f:
                    n_segments = f['eeg/segments'].shape[0]
                    for seg_idx in range(n_segments):
                        self.segments_info.append(
                            (str(h5_path), seg_idx, patient_id, label,
                             dataset, recording_state))
            except Exception as e:
                print(f"Warning: Could not read {h5_path}: {e}")

    def __len__(self):
        return len(self.segments_info)

    def __getitem__(self, idx):
        file_path, segment_idx, patient_id, label, dataset, recording_state = \
            self.segments_info[idx]

        with h5py.File(file_path, 'r') as f:
            eeg_data = f['eeg/segments'][segment_idx][:]  # (C, T)
            # Load channel info for variable-channel support
            if 'eeg/channel_coords' in f:
                file_coords = f['eeg/channel_coords'][:]
            else:
                file_coords = None
            file_ch_names = [
                x.decode() if isinstance(x, bytes) else x
                for x in f['eeg/channel_names'][:]
            ]
            if 'channel_mask' in f:
                file_mask = f['channel_mask'][:]
            else:
                file_mask = None

        C, T = eeg_data.shape

        if C > self.n_channels:
            eeg_data = eeg_data[:self.n_channels, :]
        elif C < self.n_channels:
            eeg_data = np.pad(eeg_data, ((0, self.n_channels - C), (0, 0)))

        if T > self.max_length:
            eeg_data = eeg_data[:, :self.max_length]
        elif T < self.max_length:
            eeg_data = np.pad(eeg_data, ((0, 0), (0, self.max_length - T)))

        eeg_tensor = torch.from_numpy(eeg_data.astype(np.float32))

        # Channel mask — use file-level mask if available, else dataset-level
        if self.n_channels > 19 and file_mask is not None:
            channel_mask = np.zeros(self.n_channels, dtype=np.float32)
            n_copy = min(len(file_mask), self.n_channels)
            channel_mask[:n_copy] = file_mask[:n_copy]
        else:
            channel_mask = get_dataset_channel_mask(dataset, max_channels=self.n_channels)
        channel_mask = torch.from_numpy(channel_mask)
        reference_type_id = get_reference_type_id(dataset)

        # Channel coords for variable spatial RoPE
        from utils.core import EEGConfig
        coords = np.zeros((self.n_channels, 2), dtype=np.float32)
        if file_coords is not None:
            n_copy = min(len(file_coords), self.n_channels)
            for i in range(n_copy):
                if channel_mask[i] > 0.5:
                    coords[i] = file_coords[i]
        else:
            aliases = {'T7': 'T3', 'T8': 'T4', 'P7': 'T5', 'P8': 'T6'}
            for i, ch in enumerate(file_ch_names[:min(C, self.n_channels)]):
                if channel_mask[i] < 0.5:
                    continue
                if ch in EEGConfig.CHANNEL_COORDS:
                    coords[i] = EEGConfig.CHANNEL_COORDS[ch]
                elif aliases.get(ch, ch) in EEGConfig.CHANNEL_COORDS:
                    coords[i] = EEGConfig.CHANNEL_COORDS[aliases[ch]]

        return {
            'eeg': eeg_tensor,
            'label': label,
            'patient_id': patient_id,
            'dataset': dataset,
            'recording_state': recording_state,
            'channel_mask': channel_mask,
            'reference_type_id': reference_type_id,
            'channel_coords': torch.from_numpy(coords),
        }


class RegressionDataset(Dataset):
    """Loads EEG segments for regression tasks from regression_v2 split format."""

    def __init__(
        self,
        entries: List[dict],
        target_key: str,
        max_length: int = 48000,
        n_channels: int = 19,
        use_v5: bool = True,
    ):
        self.max_length = max_length
        self.n_channels = n_channels
        # (h5_path, seg_idx, patient_id, target_value, dataset, recording_state)
        self.segments_info = []

        for entry in entries:
            dataset = entry['dataset']
            if dataset in EXCLUDED_DATASETS:
                continue
            v3_path = f"data/processed_v3_minimal/{dataset}/{entry['file']}"
            h5_path = Path(remap_to_v5(v3_path) if use_v5 else v3_path)
            if not h5_path.exists():
                continue
            patient_id = entry.get('patient_id', Path(entry['file']).stem)
            target_val = entry[target_key]
            if target_val is None:
                continue
            recording_state = extract_recording_state(str(h5_path), dataset)
            try:
                with h5py.File(h5_path, 'r') as f:
                    n_segments = f['eeg/segments'].shape[0]
                    for seg_idx in range(n_segments):
                        self.segments_info.append(
                            (str(h5_path), seg_idx, patient_id, float(target_val),
                             dataset, recording_state))
            except Exception as e:
                print(f"Warning: Could not read {h5_path}: {e}")

    def __len__(self):
        return len(self.segments_info)

    def __getitem__(self, idx):
        file_path, segment_idx, patient_id, target_val, dataset, recording_state = \
            self.segments_info[idx]

        with h5py.File(file_path, 'r') as f:
            eeg_data = f['eeg/segments'][segment_idx][:]
            if 'eeg/channel_coords' in f:
                file_coords = f['eeg/channel_coords'][:]
            else:
                file_coords = None
            file_ch_names = [
                x.decode() if isinstance(x, bytes) else x
                for x in f['eeg/channel_names'][:]
            ]
            if 'channel_mask' in f:
                file_mask = f['channel_mask'][:]
            else:
                file_mask = None

        C, T = eeg_data.shape
        if C > self.n_channels:
            eeg_data = eeg_data[:self.n_channels, :]
        elif C < self.n_channels:
            eeg_data = np.pad(eeg_data, ((0, self.n_channels - C), (0, 0)))
        if T > self.max_length:
            eeg_data = eeg_data[:, :self.max_length]
        elif T < self.max_length:
            eeg_data = np.pad(eeg_data, ((0, 0), (0, self.max_length - T)))

        eeg_tensor = torch.from_numpy(eeg_data.astype(np.float32))

        if self.n_channels > 19 and file_mask is not None:
            channel_mask = np.zeros(self.n_channels, dtype=np.float32)
            n_copy = min(len(file_mask), self.n_channels)
            channel_mask[:n_copy] = file_mask[:n_copy]
        else:
            channel_mask = get_dataset_channel_mask(dataset, max_channels=self.n_channels)
        channel_mask = torch.from_numpy(channel_mask)
        reference_type_id = get_reference_type_id(dataset)

        from utils.core import EEGConfig
        coords = np.zeros((self.n_channels, 2), dtype=np.float32)
        if file_coords is not None:
            n_copy = min(len(file_coords), self.n_channels)
            for i in range(n_copy):
                if channel_mask[i] > 0.5:
                    coords[i] = file_coords[i]
        else:
            aliases = {'T7': 'T3', 'T8': 'T4', 'P7': 'T5', 'P8': 'T6'}
            for i, ch in enumerate(file_ch_names[:min(C, self.n_channels)]):
                if channel_mask[i] < 0.5:
                    continue
                if ch in EEGConfig.CHANNEL_COORDS:
                    coords[i] = EEGConfig.CHANNEL_COORDS[ch]
                elif aliases.get(ch, ch) in EEGConfig.CHANNEL_COORDS:
                    coords[i] = EEGConfig.CHANNEL_COORDS[aliases[ch]]

        return {
            'eeg': eeg_tensor,
            'label': target_val,
            'patient_id': patient_id,
            'dataset': dataset,
            'recording_state': recording_state,
            'channel_mask': channel_mask,
            'reference_type_id': reference_type_id,
            'channel_coords': torch.from_numpy(coords),
        }


# ── Model loading ────────────────────────────────────────────────────────

def load_v3_model(checkpoint_path: str, device: str = 'cuda',
                  condition_cache_path: str = 'data/condition_embeddings.pt'):
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    config = ckpt.get('config', {})

    max_channels = config.get('max_channels', config.get('n_channels', 19))
    model = EEGEncoderV3(
        n_channels=config.get('n_channels', 19),
        hidden_dim=config.get('hidden_dim', 1024),
        n_heads=config.get('n_heads', 16),
        n_kv_heads=config.get('n_kv_heads', 4),
        n_layers=config.get('n_layers', 16),
        patch_size=config.get('patch_size', 32),
        dropout=0.0,
        ffn_multiplier=config.get('ffn_multiplier', 8.0 / 3.0),
        rope_base=config.get('rope_base', 500_000.0),
        n_registers=config.get('n_registers', 8),
        use_spatial_rope=config.get('use_spatial_rope', True),
        use_modality_tokens=config.get('use_modality_tokens', True),
        use_condition_encoding=True,
        condition_cache_path=condition_cache_path,
        max_channels=max_channels,
    )
    model.load_state_dict(ckpt['model_state_dict'], strict=False)
    model.to(device).eval()

    print(f"Loaded v3 model: {sum(p.numel() for p in model.parameters()):,} params")
    print(f"  hidden_dim={model.hidden_dim}, n_layers={model.n_layers}, "
          f"n_registers={model.n_registers}, max_channels={model.max_channels}")
    print(f"  condition_encoding={model.use_condition_encoding}, "
          f"spatial_rope={model.use_spatial_rope}")

    return model, config


def create_random_v3_model(config: dict, device: str = 'cuda',
                           condition_cache_path: str = 'data/condition_embeddings.pt'):
    model = EEGEncoderV3(
        n_channels=config.get('n_channels', 19),
        hidden_dim=config.get('hidden_dim', 1024),
        n_heads=config.get('n_heads', 16),
        n_kv_heads=config.get('n_kv_heads', 4),
        n_layers=config.get('n_layers', 16),
        patch_size=config.get('patch_size', 32),
        dropout=0.0,
        ffn_multiplier=config.get('ffn_multiplier', 8.0 / 3.0),
        rope_base=config.get('rope_base', 500_000.0),
        n_registers=config.get('n_registers', 8),
        use_spatial_rope=config.get('use_spatial_rope', True),
        use_modality_tokens=config.get('use_modality_tokens', True),
        use_condition_encoding=True,
        condition_cache_path=condition_cache_path,
        max_channels=config.get('max_channels', config.get('n_channels', 19)),
    )
    model.to(device).eval()
    return model


# ── Embedding extraction ─────────────────────────────────────────────────

@torch.no_grad()
def extract_embeddings(
    model: EEGEncoderV3,
    dataloader: DataLoader,
    device: str,
    pooling: str = 'mean',
    vqvae: Optional['VQVAE'] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Extract embeddings. Returns (embeddings, labels, patient_ids).

    Matches training pipeline: applies channel_mask, passes reference_type_ids
    and condition_keys to model.encode().  No per-channel normalization (training
    does not apply any).

    Args:
        pooling: 'mean' for mean over all patch positions,
                 'last' for the last patch position (best for causal models).
        vqvae: Optional VQ-VAE model. If provided, hidden states are quantized
               and reconstructed before pooling (measures VQ-VAE information loss).
    """
    all_emb, all_lab, all_pid = [], [], []

    for batch in tqdm(dataloader, desc="  Embedding", leave=False):
        eeg = batch['eeg'].to(device)

        # Channel mask — zero out absent channels (same as training forward())
        channel_mask = batch.get('channel_mask')
        if channel_mask is not None:
            channel_mask = channel_mask.to(device)
            eeg = eeg * channel_mask.unsqueeze(-1)

        # Reference type IDs for spatial RoPE
        reference_type_ids = batch.get('reference_type_ids')
        if reference_type_ids is not None:
            reference_type_ids = reference_type_ids.to(device)

        # Condition keys for condition encoding
        condition_keys = None
        if 'dataset' in batch and 'recording_state' in batch:
            condition_keys = list(zip(batch['dataset'], batch['recording_state']))

        # Channel coords for variable spatial RoPE
        channel_coords = batch.get('channel_coords')
        if channel_coords is not None:
            channel_coords = channel_coords.to(device)

        out = model.encode(
            eeg,
            condition_keys=condition_keys,
            channel_mask=channel_mask,
            reference_type_ids=reference_type_ids,
            channel_coords=channel_coords,
        )
        hidden = out['hidden']  # (B, n_patches, D)

        # Apply VQ-VAE quantization + reconstruction if specified
        if vqvae is not None:
            B, P, D = hidden.shape
            flat = hidden.reshape(B * P, D)
            hidden = vqvae.reconstruct(flat).reshape(B, P, D)

        if pooling == 'last':
            pooled = hidden[:, -1, :]  # (B, D) — last patch, has full causal context
        else:
            pooled = hidden.mean(dim=1)  # (B, D)

        all_emb.append(pooled.cpu().numpy())
        all_lab.append(batch['label'].numpy())
        all_pid.extend(batch['patient_id'])

    return np.concatenate(all_emb), np.concatenate(all_lab), all_pid


def eval_collate_fn(batch: List[Dict]) -> Dict:
    """Collate function that stacks EEG + metadata for eval."""
    result = {
        'eeg': torch.stack([b['eeg'] for b in batch]),
        'label': torch.tensor([b['label'] for b in batch]),
        'patient_id': [b['patient_id'] for b in batch],
        'channel_mask': torch.stack([b['channel_mask'] for b in batch]),
        'reference_type_ids': torch.tensor(
            [b['reference_type_id'] for b in batch], dtype=torch.long),
        'dataset': [b['dataset'] for b in batch],
        'recording_state': [b['recording_state'] for b in batch],
    }
    if 'channel_coords' in batch[0]:
        result['channel_coords'] = torch.stack([b['channel_coords'] for b in batch])
    return result


# ── Patient-level aggregation ────────────────────────────────────────────

def aggregate_to_patient(
    embeddings: np.ndarray,
    labels: np.ndarray,
    patient_ids: List[str],
    segment_selection: str = 'all',
    fixed_segments: int = 0,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Average embeddings per patient.

    Args:
        segment_selection: 'all' uses all segments, 'first_half' uses first half
            of segments per patient, 'second_half' uses second half. Segments are
            ordered chronologically (as stored in the H5 file).
        fixed_segments: If > 0, subsample each patient to exactly this many
            segments before averaging. If 0 (default), use all segments.
            Use -1 to auto-detect: subsample to min segment count across patients.
    """
    patient_data = defaultdict(lambda: {'embs': [], 'label': None})

    for emb, lab, pid in zip(embeddings, labels, patient_ids):
        patient_data[pid]['embs'].append(emb)
        patient_data[pid]['label'] = lab

    # Determine fixed segment count if auto-detect
    if fixed_segments == -1:
        fixed_segments = min(len(d['embs']) for d in patient_data.values())

    rng = np.random.RandomState(42)

    pids, embs, labs = [], [], []
    for pid, data in patient_data.items():
        all_seg_embs = data['embs']
        n = len(all_seg_embs)

        if segment_selection == 'first_half':
            selected = all_seg_embs[:max(1, n // 2)]
        elif segment_selection == 'second_half':
            selected = all_seg_embs[n // 2:] if n > 1 else all_seg_embs
        else:  # 'all'
            selected = all_seg_embs

        # Subsample to fixed count if requested
        if fixed_segments > 0 and len(selected) > fixed_segments:
            idx = rng.choice(len(selected), size=fixed_segments, replace=False)
            selected = [selected[i] for i in sorted(idx)]
        elif fixed_segments > 0 and len(selected) < fixed_segments:
            # Upsample with replacement if patient has fewer segments
            idx = rng.choice(len(selected), size=fixed_segments, replace=True)
            selected = [selected[i] for i in idx]

        pids.append(pid)
        embs.append(np.mean(selected, axis=0))
        labs.append(data['label'])

    return np.array(embs), np.array(labs), pids


# ── Downstream classifiers ────────────────────────────────────────────────

def _compute_metrics(test_lab, pred, pred_proba):
    try:
        auc = roc_auc_score(test_lab, pred_proba)
    except ValueError:
        auc = float('nan')
    return {
        'auc': round(auc, 4),
        'balanced_accuracy': round(balanced_accuracy_score(test_lab, pred), 4),
        'f1': round(f1_score(test_lab, pred, average='binary'), 4),
        'accuracy': round(accuracy_score(test_lab, pred), 4),
    }


def classify_xgboost(
    train_emb: np.ndarray, train_lab: np.ndarray,
    test_emb: np.ndarray, test_lab: np.ndarray,
) -> Dict[str, float]:
    scaler = StandardScaler()
    train_s = scaler.fit_transform(train_emb)
    test_s = scaler.transform(test_emb)

    n_pos = int(train_lab.sum())
    n_neg = len(train_lab) - n_pos
    scale_pos = n_neg / max(n_pos, 1)

    clf = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=scale_pos,
        eval_metric='logloss',
        use_label_encoder=False,
        verbosity=0,
    )
    clf.fit(train_s, train_lab)

    pred = clf.predict(test_s)
    pred_proba = clf.predict_proba(test_s)[:, 1]
    return _compute_metrics(test_lab, pred, pred_proba)


def classify_tabpfn(
    train_emb: np.ndarray, train_lab: np.ndarray,
    test_emb: np.ndarray, test_lab: np.ndarray,
) -> Dict[str, float]:
    scaler = StandardScaler()
    train_s = scaler.fit_transform(train_emb)
    test_s = scaler.transform(test_emb)

    # StandardScaler produces NaN for zero-variance features (std=0 → div by 0).
    # This happens with heavily masked data (e.g. TBI with 4/19 channels).
    # Replace NaN with 0 (zero-variance features carry no information).
    train_s = np.nan_to_num(train_s, nan=0.0)
    test_s = np.nan_to_num(test_s, nan=0.0)

    # TabPFN works best with fewer features — PCA to 128 dims
    n_components = min(128, train_s.shape[0] - 1, train_s.shape[1])
    pca = PCA(n_components=n_components)
    train_s = pca.fit_transform(train_s)
    test_s = pca.transform(test_s)

    clf = TabPFNClassifier()
    clf.fit(train_s, train_lab)

    pred = clf.predict(test_s)
    pred_proba = clf.predict_proba(test_s)[:, 1]
    return _compute_metrics(test_lab, pred, pred_proba)


# ── Downstream regressors ────────────────────────────────────────────────

def _compute_regression_metrics(y_true, y_pred):
    r, p = pearsonr(y_true, y_pred)
    return {
        'pearson_r': round(float(r), 4),
        'r2': round(float(r2_score(y_true, y_pred)), 4),
        'mae': round(float(mean_absolute_error(y_true, y_pred)), 4),
        'n': len(y_true),
    }


def regress_xgboost(
    train_emb: np.ndarray, train_lab: np.ndarray,
    test_emb: np.ndarray, test_lab: np.ndarray,
) -> Dict[str, float]:
    scaler = StandardScaler()
    train_s = scaler.fit_transform(train_emb)
    test_s = scaler.transform(test_emb)

    reg = xgb.XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        verbosity=0,
    )
    reg.fit(train_s, train_lab)
    pred = reg.predict(test_s)
    return _compute_regression_metrics(test_lab, pred)


def regress_ridge(
    train_emb: np.ndarray, train_lab: np.ndarray,
    test_emb: np.ndarray, test_lab: np.ndarray,
) -> Dict[str, float]:
    scaler = StandardScaler()
    train_s = scaler.fit_transform(train_emb)
    test_s = scaler.transform(test_emb)

    reg = Ridge(alpha=1.0)
    reg.fit(train_s, train_lab)
    pred = reg.predict(test_s)
    return _compute_regression_metrics(test_lab, pred)


# ── Path helpers ─────────────────────────────────────────────────────────

V5_DATA_DIR = Path('/home/dlinsley/eeg_pretrain_v2/data/processed_v5')


def remap_to_v5(v3_path: str) -> str:
    """Remap a v3_minimal (or v4) file path to the equivalent v5 path.

    The model was trained on v5 data (robust z-score normalization), so
    evaluation should also use v5 data to eliminate preprocessing mismatch.

    Filename mapping per dataset:
        CAUEEG:         patient_00018.h5     → 00018.h5
        AD_EEG:         patient_001.h5       → sub-001_task-eyesclosed_eeg.h5
        DS004504:       patient_001.h5       → sub-001_task-eyesclosed_eeg.h5
        PEARL:          patient_01_msit.h5   → sub-01_task-msit_eeg.h5
        READTBI:        <same>.h5            → <same>.h5
        TD_BRAIN:       patient_ID_task.h5   → sub-ID_ses-1_task-TASK_eeg.h5
        PARKINSON_UCSD: patient_hc10.h5      → sub-hc10_ses-hc_task-rest_eeg.h5
                        patient_pd11.h5      → sub-pd11_ses-on_task-rest_eeg.h5
    """
    p = Path(v3_path)
    dataset = extract_dataset_from_path(v3_path)
    stem = p.stem  # e.g. 'patient_00018'

    if dataset == 'READTBI':
        v5_name = p.name
    elif dataset == 'CAUEEG':
        v5_name = stem.replace('patient_', '') + '.h5'
    elif dataset in ('AD_EEG', 'DS004504'):
        num = stem.replace('patient_', '')
        v5_name = f'sub-{num}_task-eyesclosed_eeg.h5'
    elif dataset == 'PEARL':
        rest = stem.replace('patient_', '')  # e.g. '01_msit'
        parts = rest.split('_', 1)
        v5_name = f'sub-{parts[0]}_task-{parts[1]}_eeg.h5'
    elif dataset == 'TD_BRAIN':
        rest = stem.replace('patient_', '')  # e.g. '19681349_restEC'
        parts = rest.split('_', 1)
        v5_name = f'sub-{parts[0]}_ses-1_task-{parts[1]}_eeg.h5'
        if not (V5_DATA_DIR / dataset / v5_name).exists():
            # Some subjects only have ses-2 or ses-3
            for ses in ['2', '3']:
                alt = f'sub-{parts[0]}_ses-{ses}_task-{parts[1]}_eeg.h5'
                if (V5_DATA_DIR / dataset / alt).exists():
                    v5_name = alt
                    break
    elif dataset == 'PARKINSON_UCSD':
        subj_id = stem.replace('patient_', '')  # e.g. 'hc10' or 'pd11'
        if subj_id.startswith('hc'):
            v5_name = f'sub-{subj_id}_ses-hc_task-rest_eeg.h5'
        else:
            # PD patients: v5 has separate on/off sessions; prefer on-medication
            v5_name = f'sub-{subj_id}_ses-on_task-rest_eeg.h5'
            if not (V5_DATA_DIR / dataset / v5_name).exists():
                v5_name = f'sub-{subj_id}_ses-off_task-rest_eeg.h5'
    else:
        # Unknown dataset — return original path unchanged
        return v3_path

    v5_path = str(V5_DATA_DIR / dataset / v5_name)
    return v5_path


def fix_tdbrain_path(path: str) -> str:
    """Fix tdbrain_downstream paths that reference non-existent processed_v4."""
    return path.replace('processed_v4/', 'processed_v3_minimal/')


# ── Main ─────────────────────────────────────────────────────────────────

CLASSIFICATION_SPLITS_DIR = Path('data/splits/classification_v3')
TDBRAIN_SPLITS_DIR = Path('data/splits/tdbrain_downstream')
REGRESSION_SPLITS_DIR = Path('data/splits/regression_v2')

ALL_CLASSIFICATION_TASKS = [
    'alzheimer_adeeg', 'alzheimer_caueeg', 'alzheimer_ds004504',
    'ad_vs_ftd_ds004504', 'ftd_ds004504',
    'mci_caueeg', 'vascular_dementia_caueeg',
    'tbi',
    'parkinson_ucsd', 'parkinson_caueeg',
    'apoe_e4_pearl',
]
# schizophrenia EXCLUDED — ASZED data unusable (5s recordings, broken v5, low SNR)

TDBRAIN_CLASSIFICATION_TASKS = [
    'mdd_vs_healthy', 'adhd_vs_healthy', 'sex_classification',
    'treatment_response', 'treatment_response_balanced',
]

ALL_REGRESSION_TASKS = [
    'age', 'mmse', 'naart', 'disease_duration',
    'bdi', 'rpm',
    'oddball_rt', 'bdi_post', 'adhd_post_attention', 'ybocs_post',
]

# Target key in regression split entries (matches the JSON field name)
REGRESSION_TARGET_KEYS = {
    'age': 'age',
    'mmse': 'mmse',
    'naart': 'naart',
    'disease_duration': 'disease_duration',
    'bdi': 'bdi',
    'rpm': 'rpm',
    'oddball_rt': 'oddball_rt',
    'bdi_post': 'bdi_post',
    'adhd_post_attention': 'adhd_post_attention',
    'ybocs_post': 'ybocs_post',
}


def evaluate_classification_task(
    model: EEGEncoderV3,
    task: str,
    splits_dir: Path,
    device: str,
    max_length: int,
    batch_size: int,
    fix_paths: bool = False,
    pooling: str = 'mean',
    segment_selection: str = 'all',
    fixed_segments: int = 0,
    use_v5: bool = True,
    vqvae: Optional['VQVAE'] = None,
) -> Dict[str, Dict[str, float]]:
    splits_file = splits_dir / task / 'splits.json'
    with open(splits_file) as f:
        splits = json.load(f)

    results = {}
    for split in ['train', 'test']:
        pos_files = splits[split]['positive']
        neg_files = splits[split]['negative']

        if fix_paths:
            pos_files = [fix_tdbrain_path(f) for f in pos_files]
            neg_files = [fix_tdbrain_path(f) for f in neg_files]

        if use_v5:
            pos_files = [remap_to_v5(f) for f in pos_files]
            neg_files = [remap_to_v5(f) for f in neg_files]

        n_ch = getattr(model, 'max_channels', 19)
        pos_data = ClassificationDataset(pos_files, label=1, max_length=max_length, n_channels=n_ch)
        neg_data = ClassificationDataset(neg_files, label=0, max_length=max_length, n_channels=n_ch)
        combined = ConcatDataset([pos_data, neg_data])

        loader = DataLoader(combined, batch_size=batch_size, shuffle=False,
                            num_workers=4, pin_memory=True,
                            collate_fn=eval_collate_fn)
        emb, lab, pids = extract_embeddings(model, loader, device, pooling=pooling,
                                              vqvae=vqvae)
        emb, lab, pids = aggregate_to_patient(emb, lab, pids,
                                               segment_selection=segment_selection,
                                               fixed_segments=fixed_segments)

        results[split] = (emb, lab)
        n_pos = int(lab.sum())
        n_neg = len(lab) - n_pos
        print(f"    {split.capitalize():>5}: {len(lab)} patients ({n_pos}+/{n_neg}-), "
              f"{len(pos_data)+len(neg_data)} segments"
              f"{f', subsampled to {fixed_segments} segs/patient' if fixed_segments else ''}")

    train_emb, train_lab = results['train']
    test_emb, test_lab = results['test']

    metrics = {}
    print("    Running XGBoost...")
    metrics['xgboost'] = classify_xgboost(train_emb, train_lab, test_emb, test_lab)
    print("    Running TabPFN...")
    metrics['tabpfn'] = classify_tabpfn(train_emb, train_lab, test_emb, test_lab)

    return metrics


def evaluate_regression_task(
    model: EEGEncoderV3,
    task: str,
    device: str,
    max_length: int,
    batch_size: int,
    pooling: str = 'mean',
    segment_selection: str = 'all',
    fixed_segments: int = 0,
    use_v5: bool = True,
    vqvae: Optional['VQVAE'] = None,
) -> Dict[str, Dict[str, float]]:
    splits_file = REGRESSION_SPLITS_DIR / task / 'splits.json'
    with open(splits_file) as f:
        splits = json.load(f)

    target_key = REGRESSION_TARGET_KEYS.get(task, task)

    results = {}
    for split in ['train', 'test']:
        entries = splits[split]
        n_ch = getattr(model, 'max_channels', 19)
        dataset = RegressionDataset(entries, target_key, max_length=max_length,
                                    n_channels=n_ch, use_v5=use_v5)

        if len(dataset) == 0:
            print(f"    {split.capitalize():>5}: 0 segments — skipping")
            return {}

        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                            num_workers=4, pin_memory=True,
                            collate_fn=eval_collate_fn)
        emb, lab, pids = extract_embeddings(model, loader, device, pooling=pooling,
                                              vqvae=vqvae)
        emb, lab, pids = aggregate_to_patient(emb, lab, pids,
                                               segment_selection=segment_selection,
                                               fixed_segments=fixed_segments)

        results[split] = (emb, lab)
        print(f"    {split.capitalize():>5}: {len(lab)} patients, "
              f"target range [{lab.min():.1f}, {lab.max():.1f}]"
              f"{f', subsampled to {fixed_segments} segs/patient' if fixed_segments else ''}")

    train_emb, train_lab = results['train']
    test_emb, test_lab = results['test']

    if len(test_lab) < 3:
        print(f"    Skipping — too few test patients ({len(test_lab)})")
        return {}

    metrics = {}
    print("    Running XGBoost regression...")
    metrics['xgboost'] = regress_xgboost(train_emb, train_lab, test_emb, test_lab)
    print("    Running Ridge regression...")
    metrics['ridge'] = regress_ridge(train_emb, train_lab, test_emb, test_lab)

    return metrics


def _run_eval(model, task_list, eval_fn, device, max_length, batch_size, **kwargs):
    """Run evaluation across a list of tasks with a given eval function."""
    task_results = {}
    for task in task_list:
        print(f"\n  [{task}]")
        try:
            metrics = eval_fn(model, task, device=device,
                              max_length=max_length, batch_size=batch_size, **kwargs)
            if metrics:
                task_results[task] = metrics
        except Exception as e:
            print(f"    ERROR: {e}")
    return task_results


def _run_single_eval(model, clf_tasks, tdb_tasks, reg_tasks, device, args,
                     pooling='mean', segment_selection='all', fixed_segments=0,
                     vqvae=None):
    """Run a single eval pass with given pooling and segment selection."""
    use_v5 = getattr(args, 'use_v5', True)
    results = {}

    if clf_tasks:
        clf_results = _run_eval(
            model, clf_tasks,
            lambda m, t, **kw: evaluate_classification_task(
                m, t, CLASSIFICATION_SPLITS_DIR,
                pooling=pooling, segment_selection=segment_selection,
                fixed_segments=fixed_segments, use_v5=use_v5, vqvae=vqvae, **kw),
            device, args.max_length, args.batch_size)
        results.update(clf_results)

    if tdb_tasks:
        tdb_results = _run_eval(
            model, tdb_tasks,
            lambda m, t, **kw: evaluate_classification_task(
                m, t, TDBRAIN_SPLITS_DIR, fix_paths=True,
                pooling=pooling, segment_selection=segment_selection,
                fixed_segments=fixed_segments, use_v5=use_v5, vqvae=vqvae, **kw),
            device, args.max_length, args.batch_size)
        results.update(tdb_results)

    if reg_tasks:
        reg_results = _run_eval(
            model, reg_tasks,
            lambda m, t, **kw: evaluate_regression_task(
                m, t, pooling=pooling, segment_selection=segment_selection,
                fixed_segments=fixed_segments, use_v5=use_v5, vqvae=vqvae, **kw),
            device, args.max_length, args.batch_size)
        results.update(reg_results)

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str,
                        default='checkpoints/pretrain_v3_20260208_173529/best_model.pt')
    parser.add_argument('--max_length', type=int, default=24000)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--tasks', type=str, nargs='+', default=None,
                        help='Specific tasks to evaluate (default: all)')
    parser.add_argument('--classification_only', action='store_true')
    parser.add_argument('--regression_only', action='store_true')
    parser.add_argument('--include_random', action='store_true',
                        help='Also evaluate random (untrained) v3 baseline')
    parser.add_argument('--condition_cache', type=str,
                        default='data/condition_embeddings.pt',
                        help='Path to condition embeddings cache')
    parser.add_argument('--pooling', type=str, default='mean',
                        choices=['mean', 'last'],
                        help='Pooling strategy: mean over patches or last patch (causal)')
    parser.add_argument('--segment_selection', type=str, default='all',
                        choices=['all', 'first_half', 'second_half'],
                        help='Which segments per patient to use')
    parser.add_argument('--sweep', action='store_true',
                        help='Run all 6 combos: {mean,last} x {all,first_half,second_half}')
    parser.add_argument('--output', type=str, default='eval/v3_eval_results.json')
    parser.add_argument('--output_csv', type=str, default=None,
                        help='Append results to a CSV file (for scaling law aggregation)')
    parser.add_argument('--run_name', type=str, default=None,
                        help='Name for this run in CSV output (e.g. L_100pct)')
    parser.add_argument('--fixed_segments', type=int, default=0,
                        help='Subsample all patients to this many segments before averaging. '
                             '0=disabled (default), -1=auto (use min across patients)')
    parser.add_argument('--use_v5', action='store_true', default=True,
                        help='Use v5 (robust z-score) data instead of v3_minimal (default: True)')
    parser.add_argument('--no_v5', dest='use_v5', action='store_false',
                        help='Use v3_minimal data (legacy behavior)')
    parser.add_argument('--vqvae_checkpoint', type=str, default=None,
                        help='VQ-VAE checkpoint path. If specified, also runs eval with '
                             'VQ-VAE quantized+reconstructed embeddings for comparison.')
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() else 'cpu'

    if args.use_v5:
        print(f"Using v5 data (robust z-score): {V5_DATA_DIR}")
    else:
        print("Using v3_minimal data (legacy — preprocessing mismatch with training!)")

    # Determine which tasks to run
    if args.tasks:
        clf_tasks = [t for t in args.tasks if
                     (CLASSIFICATION_SPLITS_DIR / t / 'splits.json').exists()]
        tdb_tasks = [t for t in args.tasks if
                     (TDBRAIN_SPLITS_DIR / t / 'splits.json').exists()
                     and t not in clf_tasks]
        reg_tasks = [t for t in args.tasks if
                     (REGRESSION_SPLITS_DIR / t / 'splits.json').exists()
                     and t not in clf_tasks and t not in tdb_tasks]
    else:
        clf_tasks = [] if args.regression_only else ALL_CLASSIFICATION_TASKS
        tdb_tasks = [] if args.regression_only else TDBRAIN_CLASSIFICATION_TASKS
        reg_tasks = [] if args.classification_only else ALL_REGRESSION_TASKS

    clf_tasks = [t for t in clf_tasks
                 if (CLASSIFICATION_SPLITS_DIR / t / 'splits.json').exists()]
    tdb_tasks = [t for t in tdb_tasks
                 if (TDBRAIN_SPLITS_DIR / t / 'splits.json').exists()]
    reg_tasks = [t for t in reg_tasks
                 if (REGRESSION_SPLITS_DIR / t / 'splits.json').exists()]

    print(f"\n{'='*60}")
    print(f"EEG Encoder v3 Evaluation")
    print(f"{'='*60}")
    print(f"  Classification (v3):    {len(clf_tasks)} tasks")
    print(f"  Classification (TDB):   {len(tdb_tasks)} tasks")
    print(f"  Regression:             {len(reg_tasks)} tasks")

    # Load pretrained model
    print(f"\nLoading pretrained v3 from {args.checkpoint}")
    model, config = load_v3_model(args.checkpoint, device,
                                  condition_cache_path=args.condition_cache)

    # Load VQ-VAE if specified
    vqvae_model = None
    if args.vqvae_checkpoint:
        print(f"\nLoading VQ-VAE from {args.vqvae_checkpoint}")
        vqvae_ckpt = torch.load(args.vqvae_checkpoint, map_location='cpu',
                                weights_only=False)
        vqvae_model = VQVAE(
            input_dim=vqvae_ckpt.get('input_dim', 1024),
            bottleneck_dim=vqvae_ckpt.get('bottleneck_dim', 256),
            n_codes=vqvae_ckpt.get('n_codes', 1024),
        )
        vqvae_model.load_state_dict(vqvae_ckpt['model_state_dict'])
        vqvae_model.to(device).eval()
        print(f"  VQ-VAE: n_codes={vqvae_ckpt.get('n_codes')}, "
              f"bottleneck_dim={vqvae_ckpt.get('bottleneck_dim')}, "
              f"best_loss={vqvae_ckpt.get('best_loss', 'N/A')}")

    all_results = {}

    if args.sweep:
        # Run all 6 combinations
        poolings = ['mean', 'last']
        segments = ['all', 'first_half', 'second_half']
        for pooling in poolings:
            for seg_sel in segments:
                combo_name = f"pretrained_{pooling}_{seg_sel}"
                print(f"\n{'='*60}")
                print(f"SWEEP: pooling={pooling}, segments={seg_sel}")
                print(f"{'='*60}")
                all_results[combo_name] = _run_single_eval(
                    model, clf_tasks, tdb_tasks, reg_tasks,
                    device, args, pooling=pooling, segment_selection=seg_sel,
                    fixed_segments=args.fixed_segments)

        # Also run random baseline with mean/all for comparison
        if args.include_random:
            print(f"\n{'='*60}")
            print("Random baseline (mean/all)")
            print(f"{'='*60}")
            random_model = create_random_v3_model(
                config, device, condition_cache_path=args.condition_cache)
            all_results['random_mean_all'] = _run_single_eval(
                random_model, clf_tasks, tdb_tasks, reg_tasks,
                device, args, pooling='mean', segment_selection='all',
                fixed_segments=args.fixed_segments)
    else:
        # Single eval with specified pooling/segment_selection
        pooling = args.pooling
        seg_sel = args.segment_selection
        print(f"  Pooling: {pooling}, Segments: {seg_sel}"
              f"{f', Fixed segments: {args.fixed_segments}' if args.fixed_segments else ''}")

        all_results['pretrained_v3'] = _run_single_eval(
            model, clf_tasks, tdb_tasks, reg_tasks,
            device, args, pooling=pooling, segment_selection=seg_sel,
            fixed_segments=args.fixed_segments)

        # Print per-task results
        for task, metrics in all_results['pretrained_v3'].items():
            for clf_name, clf_metrics in metrics.items():
                if 'auc' in clf_metrics:
                    print(f"    {task} ({clf_name}): AUC={clf_metrics['auc']:.3f}  "
                          f"BalAcc={clf_metrics['balanced_accuracy']:.3f}")
                elif 'pearson_r' in clf_metrics:
                    print(f"    {task} ({clf_name}): r={clf_metrics['pearson_r']:.3f}  "
                          f"R²={clf_metrics['r2']:.3f}  MAE={clf_metrics['mae']:.2f}")

        if args.include_random:
            print(f"\n{'='*60}")
            print("Evaluating random (untrained) v3 baseline")
            print(f"{'='*60}")
            random_model = create_random_v3_model(
                config, device, condition_cache_path=args.condition_cache)
            all_results['random_v3'] = _run_single_eval(
                random_model, clf_tasks, tdb_tasks, reg_tasks,
                device, args, pooling=pooling, segment_selection=seg_sel,
                fixed_segments=args.fixed_segments)

        # VQ-VAE comparison eval
        if vqvae_model is not None:
            vqvae_name = f"vqvae_nc{vqvae_model.n_codes}"
            print(f"\n{'='*60}")
            print(f"VQ-VAE comparison: {vqvae_name}")
            print(f"{'='*60}")
            all_results[vqvae_name] = _run_single_eval(
                model, clf_tasks, tdb_tasks, reg_tasks,
                device, args, pooling=pooling, segment_selection=seg_sel,
                fixed_segments=args.fixed_segments, vqvae=vqvae_model)

    # Also handle VQ-VAE in sweep mode
    if args.sweep and vqvae_model is not None:
        vqvae_name = f"vqvae_nc{vqvae_model.n_codes}"
        for pooling_s in ['mean', 'last']:
            for seg_sel_s in ['all', 'first_half', 'second_half']:
                combo_name = f"{vqvae_name}_{pooling_s}_{seg_sel_s}"
                print(f"\n{'='*60}")
                print(f"VQ-VAE SWEEP: pooling={pooling_s}, segments={seg_sel_s}")
                print(f"{'='*60}")
                all_results[combo_name] = _run_single_eval(
                    model, clf_tasks, tdb_tasks, reg_tasks,
                    device, args, pooling=pooling_s, segment_selection=seg_sel_s,
                    fixed_segments=args.fixed_segments, vqvae=vqvae_model)

    # Summary tables
    all_clf = clf_tasks + tdb_tasks
    if all_clf:
        for clf_name in ['xgboost', 'tabpfn']:
            print(f"\n{'='*70}")
            print(f"CLASSIFICATION SUMMARY — {clf_name.upper()}")
            print(f"{'='*70}")
            header = f"{'Task':<30}"
            for model_name in all_results:
                header += f"  {model_name:>14} AUC  BalAcc"
            print(header)
            print("-" * len(header))

            for task in all_clf:
                print(f"{task:<30}", end="")
                for model_name in all_results:
                    m = all_results[model_name].get(task, {}).get(clf_name, {})
                    if m:
                        print(f"  {m['auc']:>18.3f}  {m['balanced_accuracy']:.3f}", end="")
                    else:
                        print(f"  {'N/A':>18}  {'N/A':>5}", end="")
                print()

    if reg_tasks:
        print(f"\n{'='*70}")
        print(f"REGRESSION SUMMARY — XGBOOST")
        print(f"{'='*70}")
        header = f"{'Task':<25}"
        for model_name in all_results:
            header += f"  {model_name:>12}  r     R²    MAE"
        print(header)
        print("-" * len(header))

        for task in reg_tasks:
            print(f"{task:<25}", end="")
            for model_name in all_results:
                m = all_results[model_name].get(task, {}).get('xgboost', {})
                if m:
                    print(f"  {m['pearson_r']:>16.3f}  {m['r2']:.3f}  {m['mae']:.2f}", end="")
                else:
                    print(f"  {'N/A':>16}  {'N/A':>5}  {'N/A':>5}", end="")
            print()

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {output_path}")

    # Append to CSV if requested (for scaling law aggregation)
    if args.output_csv:
        csv_path = Path(args.output_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        file_exists = csv_path.exists()

        rows = []
        run_name = args.run_name or Path(args.checkpoint).parent.name
        for model_key, task_results in all_results.items():
            for task, clf_results in task_results.items():
                for clf_name, metrics in clf_results.items():
                    row = {
                        'run_name': run_name,
                        'model_key': model_key,
                        'task': task,
                        'classifier': clf_name,
                        'checkpoint': args.checkpoint,
                        'pooling': args.pooling,
                        'segment_selection': args.segment_selection,
                    }
                    row.update(metrics)
                    rows.append(row)

        if rows:
            fieldnames = list(rows[0].keys())
            # Ensure all keys are captured across rows
            for r in rows:
                for k in r:
                    if k not in fieldnames:
                        fieldnames.append(k)

            with open(csv_path, 'a', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
                if not file_exists:
                    writer.writeheader()
                writer.writerows(rows)
            print(f"CSV results appended to {csv_path}")


if __name__ == '__main__':
    main()
