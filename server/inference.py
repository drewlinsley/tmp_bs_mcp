"""
EEG inference engine: encoder loading, embedding, and prediction.
"""

import torch
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.eeg_encoder_v3 import EEGEncoderV3
from data.eeg_pretrain_dataset_safe import get_reference_type_id

# Query → task mapping
QUERY_TASK_MAP = {
    'alzheimer': [
        'alzheimer_adeeg', 'alzheimer_caueeg', 'alzheimer_ds004504',
        'ad_vs_mci_caueeg', 'ad_vs_ftd_ds004504',
    ],
    'dementia': [
        'alzheimer_adeeg', 'alzheimer_caueeg', 'alzheimer_ds004504',
        'mci_caueeg', 'vascular_dementia_caueeg',
        'ad_vs_mci_caueeg', 'dementia_vs_mci_caueeg',
    ],
    'cognitive': [
        'alzheimer_adeeg', 'alzheimer_caueeg', 'alzheimer_ds004504',
        'mci_caueeg', 'vascular_dementia_caueeg',
    ],
    'parkinson': ['parkinson_caueeg', 'parkinson_ucsd'],
    'tbi': ['tbi'],
    'traumatic': ['tbi'],
    'depression': ['mdd_vs_healthy'],
    'mood': ['mdd_vs_healthy'],
    'frontotemporal': ['ftd_ds004504', 'ad_vs_ftd_ds004504'],
    'ftd': ['ftd_ds004504', 'ad_vs_ftd_ds004504'],
    'mci': ['mci_caueeg', 'ad_vs_mci_caueeg', 'dementia_vs_mci_caueeg'],
    'vascular': ['vascular_dementia_caueeg'],
    'general': [
        'alzheimer_adeeg', 'alzheimer_caueeg', 'alzheimer_ds004504',
        'mci_caueeg', 'vascular_dementia_caueeg', 'ftd_ds004504',
        'parkinson_caueeg', 'tbi', 'mdd_vs_healthy',
    ],
    'screening': [
        'alzheimer_adeeg', 'alzheimer_caueeg', 'alzheimer_ds004504',
        'mci_caueeg', 'vascular_dementia_caueeg', 'ftd_ds004504',
        'parkinson_caueeg', 'tbi', 'mdd_vs_healthy',
    ],
}

# Task metadata for display
TASK_INFO = {
    'alzheimer_adeeg': {
        'name': "Alzheimer's Disease (AD_EEG cohort)",
        'auc': 0.91, 'n_test': 20, 'description': 'AD vs healthy controls',
    },
    'alzheimer_caueeg': {
        'name': "Alzheimer's Disease (CAUEEG cohort)",
        'auc': 0.89, 'n_test': 26, 'description': 'AD vs healthy controls',
    },
    'alzheimer_ds004504': {
        'name': "Alzheimer's Disease (DS004504 cohort)",
        'auc': 0.91, 'n_test': 20, 'description': 'AD vs healthy controls',
    },
    'mci_caueeg': {
        'name': 'Mild Cognitive Impairment',
        'auc': 0.73, 'n_test': 40, 'description': 'MCI vs healthy controls',
    },
    'vascular_dementia_caueeg': {
        'name': 'Vascular Dementia',
        'auc': 0.95, 'n_test': 20, 'description': 'VaD vs healthy controls',
    },
    'ftd_ds004504': {
        'name': 'Frontotemporal Dementia',
        'auc': 0.85, 'n_test': 20, 'description': 'FTD vs healthy controls',
    },
    'parkinson_caueeg': {
        'name': "Parkinson's Disease (CAUEEG)",
        'auc': 0.88, 'n_test': 20, 'description': 'PD vs healthy controls',
    },
    'parkinson_ucsd': {
        'name': "Parkinson's Disease (UCSD)",
        'auc': 0.74, 'n_test': 14, 'description': 'PD vs healthy controls',
    },
    'tbi': {
        'name': 'Traumatic Brain Injury',
        'auc': 0.87, 'n_test': 32, 'description': 'TBI vs healthy controls',
    },
    'mdd_vs_healthy': {
        'name': 'Major Depressive Disorder',
        'auc': 0.76, 'n_test': 74, 'description': 'Depression vs healthy controls',
    },
    'ad_vs_mci_caueeg': {
        'name': 'AD vs MCI (differential)',
        'auc': 0.76, 'n_test': 20, 'description': 'Alzheimer vs MCI',
    },
    'ad_vs_ftd_ds004504': {
        'name': 'AD vs FTD (differential)',
        'auc': 0.86, 'n_test': 20, 'description': 'Alzheimer vs FTD',
    },
    'dementia_vs_mci_caueeg': {
        'name': 'Dementia vs MCI',
        'auc': 0.83, 'n_test': 20, 'description': 'Dementia vs MCI',
    },
}


class EEGInferenceEngine:
    """Wraps the frozen encoder for inference."""

    def __init__(self, checkpoint_path: str, device: str = 'cuda'):
        self.device = device
        ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        config = ckpt.get('config', {})
        self.max_channels = config.get('max_channels', config.get('n_channels', 19))
        self.hidden_dim = config.get('hidden_dim', 512)

        self.model = EEGEncoderV3(
            n_channels=config.get('n_channels', 19),
            hidden_dim=self.hidden_dim,
            n_heads=config.get('n_heads', 8),
            n_kv_heads=config.get('n_kv_heads', 2),
            n_layers=config.get('n_layers', 8),
            patch_size=config.get('patch_size', 32),
            dropout=0.0,
            ffn_multiplier=config.get('ffn_multiplier', 8.0 / 3.0),
            rope_base=config.get('rope_base', 500_000.0),
            n_registers=config.get('n_registers', 8),
            use_spatial_rope=config.get('use_spatial_rope', True),
            use_modality_tokens=config.get('use_modality_tokens', True),
            use_condition_encoding=True,
            condition_cache_path='data/condition_embeddings.pt',
            max_channels=self.max_channels,
        )
        self.model.load_state_dict(ckpt['model_state_dict'], strict=False)
        self.model.to(device).eval()
        for p in self.model.parameters():
            p.requires_grad = False

        self.chunk_patches = 1500
        self.chunk_samples = self.chunk_patches * 32

        n_params = sum(p.numel() for p in self.model.parameters())
        print(f"Encoder loaded: {n_params:,} params, {self.hidden_dim}D, max_ch={self.max_channels}")

    @torch.no_grad()
    def encode(self, eeg_data: np.ndarray, channel_mask: np.ndarray,
               channel_coords: np.ndarray, metadata: Dict) -> np.ndarray:
        """
        Encode full EEG recording → single embedding vector.

        Args:
            eeg_data: (max_channels, n_samples) float32
            channel_mask: (max_channels,) float32
            channel_coords: (max_channels, 2) float32
            metadata: dict with recording info

        Returns:
            embedding: (hidden_dim,) float32
        """
        device = self.device

        eeg = torch.from_numpy(eeg_data).unsqueeze(0).to(device)
        mask = torch.from_numpy(channel_mask).unsqueeze(0).to(device)
        coords = torch.from_numpy(channel_coords).unsqueeze(0).to(device)

        # Zero out inactive channels
        eeg = eeg * mask.unsqueeze(-1)

        # Trim to patch boundary
        ps = 32
        T = eeg.shape[2]
        eeg = eeg[:, :, :T // ps * ps]
        if eeg.shape[2] < ps:
            raise ValueError(f"Recording too short: {T} samples ({T/200:.1f}s). Need at least {ps} ({ps/200:.1f}s).")

        # Use dataset-specific condition key and reference type if known
        dataset = metadata.get('dataset', 'unknown')
        rec_state = metadata.get('recording_state', 'resting eyes closed')
        condition_keys = [(dataset, rec_state)]

        from data.eeg_pretrain_dataset_safe import get_reference_type_id
        ref_id = get_reference_type_id(dataset) if dataset != 'unknown' else 0
        ref_ids = torch.tensor([ref_id], dtype=torch.long, device=device)

        # Chunk and encode
        all_hidden = []
        for start in range(0, eeg.shape[2], self.chunk_samples):
            chunk = eeg[:, :, start:start + self.chunk_samples]
            if chunk.shape[2] < ps:
                break
            out = self.model.encode(
                chunk,
                condition_keys=condition_keys,
                channel_mask=mask,
                reference_type_ids=ref_ids,
                channel_coords=coords,
            )
            all_hidden.append(out['hidden'].cpu())

        all_hidden = torch.cat(all_hidden, dim=1)
        embedding = all_hidden.mean(dim=1).squeeze(0).numpy()
        return embedding

    def map_query_to_tasks(self, query: str) -> List[str]:
        """Map a natural language query to relevant task names."""
        query_lower = query.lower()
        tasks = set()

        for keyword, task_list in QUERY_TASK_MAP.items():
            if keyword in query_lower:
                tasks.update(task_list)

        if not tasks:
            # Default to general screening
            tasks = set(QUERY_TASK_MAP['general'])

        return sorted(tasks)

    def predict(self, embedding: np.ndarray, tasks: List[str]) -> Dict:
        """
        Run predictions using the embedding.

        For now, returns the embedding with task metadata.
        Full SFT prediction will be added in Phase 2.

        Returns dict of {task_name: {probability, classification, confidence, model_auc}}.
        """
        # Phase 1: Return encoder-based analysis (embedding similarity to training cohorts)
        # Phase 2: Will add SFT model for proper Yes/No probability per task
        results = {}
        for task in tasks:
            info = TASK_INFO.get(task, {})
            results[task] = {
                'probability': None,  # Phase 2: SFT prediction
                'classification': 'unavailable',
                'confidence': 0.0,
                'model_auc': info.get('auc', 0.0),
                'n_test': info.get('n_test', 0),
                'description': info.get('description', task),
                'name': info.get('name', task),
                'embedding_available': True,
            }
        return results

    def get_supported_conditions(self) -> List[Dict]:
        """Return list of supported conditions with performance metrics."""
        return [
            {'task': task, **info}
            for task, info in sorted(TASK_INFO.items(), key=lambda x: -x[1]['auc'])
        ]

    def get_model_card(self) -> str:
        """Return model card text."""
        return f"""# NeoCog EEG Encoder — Model Card

## Architecture
- **Type**: EEGEncoderV3 (Transformer with SwiGLU, GQA, Spatial RoPE)
- **Parameters**: {sum(p.numel() for p in self.model.parameters()):,}
- **Hidden dim**: {self.hidden_dim}
- **Max channels**: {self.max_channels}
- **Patch size**: 32 samples (160ms at 200Hz)
- **Context**: Up to 4 minutes per chunk (1500 patches)

## Training
- **Objective**: Self-supervised next-patch prediction + spectral feature prediction
- **Data**: ~4000 EEG recordings from 7 clinical datasets
- **Datasets**: AD_EEG, CAUEEG, DS004504, PEARL, TD_BRAIN, READTBI, DORTMUND
- **Channel range**: 4 (portable) to 64 (HD-EEG) channels
- **Preprocessing**: 200Hz resample, robust z-score normalization

## Validation
- Evaluated on held-out patients (no train/test patient overlap)
- XGBoost + TabPFN classifiers on frozen encoder embeddings
- Best AUC: 0.95 (Vascular Dementia), 0.91 (Alzheimer's)
- Supports 14 classification tasks and 3 regression tasks

## Limitations
- This is a **screening tool**, NOT a diagnostic device
- Not evaluated by FDA/CE or any regulatory body
- Trained on research-grade EEG — clinical EEG may differ
- Performance varies by condition (AUC 0.65-0.95)
- Small test sets (14-120 patients) — uncertainty is substantial
- All AI-generated clinical insights require verification by a qualified healthcare professional
"""
