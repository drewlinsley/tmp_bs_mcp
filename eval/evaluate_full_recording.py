#!/usr/bin/env python3
"""
Full-recording evaluation: embed entire recordings, then classify/regress.

For each H5 file:
  1. Concatenate all segments (non-overlapping stitch)
  2. Process through encoder in chunks
  3. Mean-pool all patch hidden states → single embedding per file
  4. Average embeddings per patient
  5. Run XGBoost + TabPFN
"""

import torch
import json
import h5py
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm
import argparse
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.eeg_encoder_v3 import EEGEncoderV3
from data.eeg_pretrain_dataset_safe import (
    get_dataset_channel_mask, get_reference_type_id,
)
from utils.core import EEGConfig

try:
    from tabpfn import TabPFNClassifier
    HAS_TABPFN = True
except ImportError:
    HAS_TABPFN = False

from xgboost import XGBClassifier, XGBRegressor
from sklearn.metrics import roc_auc_score
from sklearn.decomposition import PCA
from scipy.stats import pearsonr

# Import path remapping from the standard eval script
from eval.evaluate_v3_linear_probe import remap_to_v5, fix_tdbrain_path, EXCLUDED_DATASETS


# ── Model loading ────────────────────────────────────────────────────────

def load_model(checkpoint_path: str, device: str = 'cuda'):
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
        condition_cache_path='data/condition_embeddings.pt',
        max_channels=max_channels,
    )
    model.load_state_dict(ckpt['model_state_dict'], strict=False)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad = False

    print(f"Loaded: {sum(p.numel() for p in model.parameters()):,} params, "
          f"{config.get('hidden_dim')}D/{config.get('n_layers')}L, max_ch={max_channels}")
    return model, config


# ── Full-recording embedding ─────────────────────────────────────────────

STRIDE = 12000  # Non-overlapping portion per segment (50% overlap with 24000 seg length)

def load_full_recording(h5_path: str, max_channels: int = 19):
    """Load all segments from H5 and stitch into continuous recording."""
    with h5py.File(h5_path, 'r') as f:
        segments = f['eeg/segments'][:]
        n_seg = segments.shape[0]
        if n_seg == 1:
            eeg = segments[0]
        else:
            parts = [segments[i, :, :STRIDE] for i in range(n_seg - 1)]
            parts.append(segments[-1])
            eeg = np.concatenate(parts, axis=1)

        file_coords = f['eeg/channel_coords'][:] if 'eeg/channel_coords' in f else None
        ch_names = [x.decode() if isinstance(x, bytes) else x for x in f['eeg/channel_names'][:]]
        file_mask = f['channel_mask'][:] if 'channel_mask' in f else None

    n_native = eeg.shape[0]
    if n_native < max_channels:
        eeg = np.pad(eeg, ((0, max_channels - n_native), (0, 0)))
    elif n_native > max_channels:
        eeg = eeg[:max_channels]
        n_native = max_channels

    # Channel mask
    if max_channels > 19 and file_mask is not None:
        mask = np.zeros(max_channels, dtype=np.float32)
        mask[:min(len(file_mask), max_channels)] = file_mask[:max_channels]
    elif max_channels <= 19:
        mask = None
    else:
        mask = np.zeros(max_channels, dtype=np.float32)
        mask[:n_native] = 1.0

    # Coords
    coords = np.zeros((max_channels, 2), dtype=np.float32)
    aliases = {'T7': 'T3', 'T8': 'T4', 'P7': 'T5', 'P8': 'T6'}
    if file_coords is not None:
        for i in range(min(len(file_coords), max_channels)):
            if mask is None or mask[i] > 0.5:
                coords[i] = file_coords[i]
    else:
        for i, ch in enumerate(ch_names[:min(n_native, max_channels)]):
            if mask is not None and mask[i] < 0.5:
                continue
            if ch in EEGConfig.CHANNEL_COORDS:
                coords[i] = EEGConfig.CHANNEL_COORDS[ch]
            elif aliases.get(ch, ch) in EEGConfig.CHANNEL_COORDS:
                coords[i] = EEGConfig.CHANNEL_COORDS[aliases[ch]]

    ps = 32
    eeg = eeg[:, :eeg.shape[1] // ps * ps]
    return torch.from_numpy(eeg.astype(np.float32)), mask, coords


def extract_recording_state(filepath, dataset):
    fname = Path(filepath).stem
    states = {
        'AD_EEG': 'resting eyes closed', 'DS004504': 'resting eyes closed',
        'PARKINSON_UCSD': 'resting eyes closed', 'READTBI': 'clinical assessment',
        'CAUEEG': 'resting eyes closed', 'LEMON': 'resting eyes closed',
        'DEPRESSION': 'resting', 'SRM': 'resting eyes closed',
    }
    if dataset in states:
        return states[dataset]
    if dataset == 'DORTMUND':
        return 'resting eyes closed' if 'EyesClosed' in fname else 'resting eyes open'
    if dataset == 'PEARL':
        if 'rest' in fname: return 'resting'
        if 'msit' in fname: return 'MSIT task'
        if 'sternberg' in fname: return 'Sternberg task'
    if dataset == 'TD_BRAIN':
        return 'resting eyes open' if 'restEO' in fname else 'resting eyes closed'
    return 'unknown'


@torch.no_grad()
def embed_full_recording(model, h5_path, dataset, device, chunk_patches=1500):
    """Embed entire recording → one pooled vector."""
    max_ch = model.max_channels
    eeg, file_mask, coords = load_full_recording(h5_path, max_channels=max_ch)
    if eeg.shape[1] < 32:
        return None

    if file_mask is not None:
        channel_mask = torch.from_numpy(file_mask).unsqueeze(0).to(device)
    else:
        channel_mask = torch.from_numpy(
            get_dataset_channel_mask(dataset, max_channels=max_ch)
        ).unsqueeze(0).to(device)

    channel_coords = torch.from_numpy(coords).unsqueeze(0).to(device)
    ref_ids = torch.tensor([get_reference_type_id(dataset)], dtype=torch.long, device=device)
    rec_state = extract_recording_state(h5_path, dataset)
    condition_keys = [(dataset, rec_state)]

    chunk_samples = chunk_patches * 32
    all_hidden = []
    for start in range(0, eeg.shape[1], chunk_samples):
        chunk = eeg[:, start:start + chunk_samples].unsqueeze(0).to(device)
        chunk = chunk * channel_mask.unsqueeze(-1)
        out = model.encode(
            chunk, condition_keys=condition_keys, channel_mask=channel_mask,
            reference_type_ids=ref_ids, channel_coords=channel_coords,
        )
        all_hidden.append(out['hidden'].cpu())

    all_hidden = torch.cat(all_hidden, dim=1)
    return all_hidden.mean(dim=1).squeeze(0).numpy()


# ── Classifiers / Regressors ─────────────────────────────────────────────

def run_classification(train_emb, train_lab, test_emb, test_lab):
    results = {}
    # XGBoost
    clf = XGBClassifier(n_estimators=100, max_depth=4, use_label_encoder=False,
                        eval_metric='logloss', verbosity=0)
    clf.fit(train_emb, train_lab)
    probs = clf.predict_proba(test_emb)[:, 1]
    auc = float(roc_auc_score(test_lab, probs))
    results['xgboost'] = {
        'auc': auc,
        'y_true': [int(y) for y in test_lab],
        'y_prob': [float(p) for p in probs],
    }
    # TabPFN
    if HAS_TABPFN:
        n_comp = min(128, train_emb.shape[1], train_emb.shape[0])
        pca = PCA(n_components=n_comp)
        tr_pca = pca.fit_transform(train_emb)
        te_pca = pca.transform(test_emb)
        try:
            clf = TabPFNClassifier(device='cpu', N_ensemble_configurations=16,
                                   ignore_pretraining_limits=True)
        except TypeError:
            try:
                clf = TabPFNClassifier(device='cpu', ignore_pretraining_limits=True)
            except TypeError:
                clf = TabPFNClassifier(device='cpu')
        clf.fit(tr_pca, train_lab)
        probs = clf.predict_proba(te_pca)[:, 1]
        auc = float(roc_auc_score(test_lab, probs))
        results['tabpfn'] = {
            'auc': auc,
            'y_true': [int(y) for y in test_lab],
            'y_prob': [float(p) for p in probs],
            }
    return results


def run_regression(train_emb, train_lab, test_emb, test_lab):
    reg = XGBRegressor(n_estimators=100, max_depth=4, verbosity=0)
    reg.fit(train_emb, train_lab)
    preds = reg.predict(test_emb)
    if np.std(test_lab) < 1e-8 or np.std(preds) < 1e-8:
        return {'xgboost': {'pearson_r': 0.0, 'p_value': 1.0,
                            'y_true': [float(y) for y in test_lab],
                            'y_pred': [float(p) for p in preds]}}
    r, p = pearsonr(test_lab, preds)
    return {'xgboost': {'pearson_r': float(r), 'p_value': float(p),
                        'y_true': [float(y) for y in test_lab],
                        'y_pred': [float(p) for p in preds]}}


# ── Task loading ─────────────────────────────────────────────────────────

def resolve_h5_path(path_str: str, dataset: str = None) -> Optional[str]:
    """Resolve a split file path to an actual H5 file on disk."""
    # Direct path
    p = Path(path_str)
    if p.exists():
        return str(p)

    # v5 remap
    v5 = remap_to_v5(path_str)
    if Path(v5).exists():
        return v5

    # v6 directory
    v6_base = Path('/home/dlinsley/eeg_pretrain_v2/data/processed_v6')
    if dataset:
        v6_path = v6_base / dataset / Path(path_str).name
        if v6_path.exists():
            return str(v6_path)
        # Try with _eeg suffix
        v6_path2 = v6_base / dataset / (Path(path_str).stem + '_eeg.h5')
        if v6_path2.exists():
            return str(v6_path2)

    return None


def load_classification_v3_task(task: str):
    """Load classification_v3 or tdbrain task → list of (h5_path, label, dataset, patient_id)."""
    # Try classification_v3 first, then tdbrain
    for splits_dir in ['data/splits/classification_v3', 'data/splits/tdbrain_downstream']:
        sp = Path(f'{splits_dir}/{task}/splits.json')
        if sp.exists():
            break
    else:
        return None

    with open(sp) as f:
        data = json.load(f)

    datasets = data.get('datasets', ['unknown'])

    entries = {}
    for split in ['train', 'test']:
        items = []
        split_data = data.get(split, {})
        if isinstance(split_data, dict):
            for label_name, files in split_data.items():
                label = 1 if label_name == 'positive' else 0
                for fpath in files:
                    # Fix tdbrain paths
                    if 'processed_v4' in fpath:
                        fpath = fix_tdbrain_path(fpath)
                    ds = None
                    for d in datasets:
                        if d in fpath:
                            ds = d
                            break
                    if ds and ds in EXCLUDED_DATASETS:
                        continue
                    resolved = resolve_h5_path(fpath, ds)
                    if resolved:
                        pid = Path(resolved).stem
                        items.append((resolved, label, ds or datasets[0], pid))
        entries[split] = items
    return entries


def load_regression_task(task: str):
    """Load regression_v2 task → list of (h5_path, label, dataset, patient_id)."""
    sp = Path(f'data/splits/regression_v2/{task}/splits.json')
    if not sp.exists():
        return None
    with open(sp) as f:
        data = json.load(f)

    target_keys = {'age': 'age', 'mmse': 'mmse', 'bdi': 'bdi', 'rpm': 'rpm',
                   'naart': 'naart', 'disease_duration': 'disease_duration'}
    target_key = target_keys.get(task, task)

    entries = {}
    for split in ['train', 'test']:
        items = []
        for entry in data.get(split, []):
            ds = entry.get('dataset', 'unknown')
            if ds in EXCLUDED_DATASETS:
                continue
            val = entry.get(target_key)
            if val is None:
                continue
            fpath = f"data/processed_v3_minimal/{ds}/{entry['file']}"
            resolved = resolve_h5_path(fpath, ds)
            if resolved:
                pid = entry.get('patient_id', Path(entry['file']).stem)
                items.append((resolved, float(val), ds, pid))
        entries[split] = items
    return entries


def load_new_task(splits_dir: str, task: str):
    """Load new-format task (dortmund/srm/depression) → entries."""
    sp = Path(f'data/splits/{splits_dir}/{task}/splits.json')
    if not sp.exists():
        return None
    with open(sp) as f:
        data = json.load(f)

    v6_base = Path('/home/dlinsley/eeg_pretrain_v2/data/processed_v6')
    entries = {}
    for split in ['train', 'test']:
        items = []
        for entry in data.get(split, []):
            h5_file = entry['file']
            label = entry['label']
            ds = h5_file.split('/')[0]
            h5_path = v6_base / h5_file
            if not h5_path.exists():
                continue
            pid = Path(h5_file).stem
            items.append((str(h5_path), label, ds, pid))
        entries[split] = items
    return entries


# ── Embed + evaluate ─────────────────────────────────────────────────────

def embed_and_aggregate(model, items, device):
    """Embed all files, aggregate per patient."""
    patient_emb = {}
    patient_lab = {}
    for h5_path, label, dataset, pid in tqdm(items, leave=False):
        emb = embed_full_recording(model, h5_path, dataset, device)
        if emb is None:
            continue
        if pid not in patient_emb:
            patient_emb[pid] = []
            patient_lab[pid] = label
        patient_emb[pid].append(emb)

    if not patient_emb:
        return None, None
    emb_arr = np.array([np.mean(v, axis=0) for v in patient_emb.values()])
    lab_arr = np.array(list(patient_lab.values()))
    # Drop any patients with NaN embeddings
    valid = ~np.isnan(emb_arr).any(axis=1)
    if not valid.all():
        n_bad = (~valid).sum()
        print(f"    WARNING: dropping {n_bad} patients with NaN embeddings")
        emb_arr = emb_arr[valid]
        lab_arr = lab_arr[valid]
    return emb_arr, lab_arr


def evaluate_task(model, task_name, entries, device, is_regression=False):
    """Full pipeline: embed → aggregate → classify/regress."""
    print(f"  [{task_name}]")
    results = {}
    for split in ['train', 'test']:
        if split not in entries or not entries[split]:
            return {}
        emb, lab = embed_and_aggregate(model, entries[split], device)
        if emb is None:
            return {}
        results[split] = (emb, lab)
        n_pos = int((lab == 1).sum()) if not is_regression else len(lab)
        print(f"    {split}: {len(lab)} patients" +
              (f" ({n_pos}+/{len(lab)-n_pos}-)" if not is_regression else f" (range [{lab.min():.1f}, {lab.max():.1f}])"))

    train_emb, train_lab = results['train']
    test_emb, test_lab = results['test']

    if is_regression:
        res = run_regression(train_emb, train_lab, test_emb, test_lab)
        print(f"    → r={res['xgboost']['pearson_r']:.3f}")
    else:
        res = run_classification(train_emb, train_lab, test_emb, test_lab)
        xgb_auc = res['xgboost']['auc']
        tab_auc = res.get('tabpfn', {}).get('auc', 0)
        print(f"    → XGB={xgb_auc:.3f}, TabPFN={tab_auc:.3f}")
    return res


# ── Main ──────────────────────────────────────────────────────────────────

CLASSIFICATION_TASKS = [
    'alzheimer_adeeg', 'alzheimer_caueeg', 'alzheimer_ds004504',
    'ftd_ds004504', 'mci_caueeg', 'vascular_dementia_caueeg',
    'tbi', 'tbi_resplit', 'parkinson_ucsd', 'parkinson_caueeg',
    'mdd_vs_healthy', 'sex_classification', 'adhd_vs_healthy',
    'apoe_e4_pearl',
    # Subtyping tasks
    'ad_vs_mci_caueeg', 'dementia_vs_mci_caueeg', 'ad_vs_vad_caueeg',
    'ad_vs_parkinson_caueeg', 'mci_vs_parkinson_caueeg',
    # DS004504 resplits
    'ad_vs_ftd_resplit', 'ad_vs_healthy_ds004504_resplit',
    'ftd_vs_healthy_ds004504_resplit', 'ad_vs_ftd_ds004504',
]

REGRESSION_TASKS = ['mmse', 'age', 'bdi', 'rpm']

NEW_TASKS = [
    ('dortmund_downstream', 'sex_classification', False),
    ('dortmund_downstream', 'age_regression', True),
    ('srm_downstream', 'ravlt_total', True),
    ('srm_downstream', 'digit_span_total', True),
    ('srm_downstream', 'tmt_b', True),
    ('srm_downstream', 'stroop_interference', True),
    ('srm_downstream', 'sex_classification', False),
    ('srm_downstream', 'age_regression', True),
    ('depression_downstream', 'bdi_regression', True),
    ('depression_downstream', 'depression_high_vs_low', False),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output', default='eval/full_recording_results.json')
    args = parser.parse_args()

    model, config = load_model(args.checkpoint, args.device)
    all_results = {}

    # 1. Classification_v3 + tdbrain tasks
    print("\n=== Classification Tasks ===")
    for task in CLASSIFICATION_TASKS:
        entries = load_classification_v3_task(task)
        if entries is None:
            print(f"  [{task}] SKIPPED (no splits)")
            continue
        res = evaluate_task(model, task, entries, args.device, is_regression=False)
        all_results[task] = res

    # 2. Regression tasks
    print("\n=== Regression Tasks ===")
    for task in REGRESSION_TASKS:
        entries = load_regression_task(task)
        if entries is None:
            print(f"  [{task}] SKIPPED (no splits)")
            continue
        res = evaluate_task(model, task, entries, args.device, is_regression=True)
        all_results[task] = res

    # 3. New dataset tasks
    print("\n=== New Dataset Tasks ===")
    for splits_dir, task, is_reg in NEW_TASKS:
        entries = load_new_task(splits_dir, task)
        if entries is None:
            print(f"  [{splits_dir}/{task}] SKIPPED (no splits)")
            continue
        task_key = f"{splits_dir}/{task}"
        res = evaluate_task(model, task_key, entries, args.device, is_regression=is_reg)
        all_results[task_key] = res

    # Save
    with open(args.output, 'w') as f:
        json.dump(all_results, f, indent=2, default=float)
    print(f"\nResults saved to {args.output}")


if __name__ == '__main__':
    main()
