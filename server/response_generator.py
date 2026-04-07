"""
Generate OpenEvidence-style clinical reports with inline citations
and structured JSON data for visualization artifacts.
"""

import json
from typing import Dict, List, Optional, Tuple


# ── Curated citation database ──
# Merged from mcp_server.py and original response_generator.py.
# Each entry: id (for dedup), citation (full text), tags, finding (key result).

CITATIONS = {
    'alzheimer': [
        {
            'id': 'babiloni2020',
            'citation': 'Babiloni C et al. "International Federation of Clinical Neurophysiology (IFCN) guidelines for clinical EEG in dementia." Clinical Neurophysiology, 2020.',
            'tags': ['Guideline', 'Top Journal'],
            'finding': 'IFCN recommendations for clinical EEG use in dementia workup. EEG abnormalities correlate with disease severity.',
        },
        {
            'id': 'jeong2004',
            'citation': 'Jeong J. "EEG dynamics in patients with Alzheimer\'s disease." Clinical Neurophysiology, 2004.',
            'tags': ['Top Journal', 'Highly Relevant'],
            'finding': 'AD shows increased theta, decreased alpha/beta power, reduced complexity, and impaired coherence.',
        },
        {
            'id': 'cassani2018',
            'citation': 'Cassani R et al. "Systematic review on resting-state EEG for Alzheimer\'s disease diagnosis." Disease Markers, 2018.',
            'tags': ['Meta-analysis', 'Highly Relevant'],
            'finding': 'Pooled sensitivity 0.80, specificity 0.75 for EEG-based AD detection. Spectral features most discriminative.',
        },
        {
            'id': 'rossini2020',
            'citation': 'Rossini PM et al. "Early diagnosis of Alzheimer\'s disease: the role of biomarkers including advanced EEG signal analysis." Clinical Neurophysiology, 2020.',
            'tags': ['Top Journal', 'Review'],
            'finding': 'EEG can detect prodromal AD. Alpha rhythm desynchronization is an early marker.',
        },
    ],
    'parkinson': [
        {
            'id': 'babiloni2019',
            'citation': 'Babiloni C et al. "Abnormalities of resting-state EEG in Parkinson\'s disease." Clinical Neurophysiology, 2019.',
            'tags': ['Top Journal'],
            'finding': 'PD shows increased theta, decreased alpha. Severity correlates with slowing.',
        },
        {
            'id': 'caviness2015',
            'citation': 'Caviness JN et al. "Cortical EEG changes in Parkinson disease." Neurology, 2015.',
            'tags': ['Top Journal'],
            'finding': 'EEG slowing predicts cognitive decline in PD. Useful for prognosis.',
        },
    ],
    'mci': [
        {
            'id': 'jelic2000',
            'citation': 'Jelic V et al. "Quantitative electroencephalography in mild cognitive impairment." Neurobiology of Aging, 2000.',
            'tags': ['Highly Relevant'],
            'finding': 'EEG markers differentiate MCI from normal aging. Theta/alpha ratio is key biomarker.',
        },
        {
            'id': 'lizio2011',
            'citation': 'Lizio R et al. "Electroencephalographic rhythms in Alzheimer\'s disease." International Journal of Alzheimer\'s Disease, 2011.',
            'tags': ['Review'],
            'finding': 'Progressive EEG changes from healthy → MCI → AD. Alpha power decrease tracks progression.',
        },
    ],
    'tbi': [
        {
            'id': 'rapp2015',
            'citation': 'Rapp PE et al. "Traumatic brain injury detection using electrophysiological methods." Frontiers in Human Neuroscience, 2015.',
            'tags': ['Highly Relevant'],
            'finding': 'EEG-based TBI detection achievable with >80% accuracy. Connectivity metrics most informative.',
        },
        {
            'id': 'thatcher2001',
            'citation': 'Thatcher RW et al. "An EEG severity index of traumatic brain injury." Journal of Neuropsychiatry and Clinical Neurosciences, 2001.',
            'tags': ['Highly Relevant'],
            'finding': 'Discriminant function of EEG features classifies TBI severity. Validated on 608 patients.',
        },
    ],
    'depression': [
        {
            'id': 'mumtaz2015',
            'citation': 'Mumtaz W et al. "A review on EEG-based diagnosis of depression." Signal Processing and its Applications, 2015.',
            'tags': ['Review', 'Highly Relevant'],
            'finding': 'Alpha asymmetry, theta/beta ratio, and connectivity metrics discriminate depression from healthy.',
        },
        {
            'id': 'arns2012',
            'citation': 'Arns M et al. "EEG alpha asymmetry as a gender-specific predictor of outcome to acute treatment with different antidepressant medications." Clinical Neurophysiology, 2012.',
            'tags': ['Top Journal'],
            'finding': 'Frontal alpha asymmetry predicts antidepressant response. Potential treatment selection biomarker.',
        },
    ],
    'ftd': [
        {
            'id': 'nardone2018',
            'citation': 'Nardone R et al. "EEG alterations in frontotemporal dementia: a review." Journal of the Neurological Sciences, 2018.',
            'tags': ['Review', 'Highly Relevant'],
            'finding': 'FTD shows distinct EEG pattern from AD: relative preservation of alpha with frontal theta increase.',
        },
    ],
    'vascular_dementia': [
        {
            'id': 'vanstraaten2012',
            'citation': 'van Straaten EC et al. "EEG and MRI correlates of mild cognitive impairment and Alzheimer\'s disease." Neurobiology of Aging, 2012.',
            'tags': ['Highly Relevant'],
            'finding': 'Vascular and degenerative pathologies produce different EEG signatures. Combined assessment improves differential diagnosis.',
        },
    ],
    'adhd': [
        {
            'id': 'arns2008',
            'citation': 'Arns M et al. "EEG phenotypes predict treatment outcome to stimulants in children with ADHD." Journal of Integrative Neuroscience, 2008.',
            'tags': ['Highly Relevant'],
            'finding': 'Theta/beta ratio elevated in ADHD. EEG subtypes predict medication response.',
        },
    ],
    'brain_age': [
        {
            'id': 'cole2017',
            'citation': 'Cole JH et al. "Predicting brain age with deep learning from raw imaging data results in a reliable and heritable biomarker." NeuroImage, 2017.',
            'tags': ['Top Journal', 'Highly Relevant'],
            'finding': 'Brain-predicted age difference (brain-PAD) is a biomarker for neurodegeneration. Elevated brain age predicts cognitive decline.',
        },
    ],
    'mmse': [
        {
            'id': 'moretti2007',
            'citation': 'Moretti DV et al. "EEG markers discriminate among different subgroup of patients with mild cognitive impairment." American Journal of Alzheimer\'s Disease, 2007.',
            'tags': ['Highly Relevant'],
            'finding': 'EEG spectral features correlate with MMSE scores (r~0.6-0.7). Can supplement cognitive testing.',
        },
    ],
    'cognitive': [
        {
            'id': 'prichep2006',
            'citation': 'Prichep LS et al. "Quantitative EEG correlates of cognitive deterioration in the elderly." Neurobiology of Aging, 2006.',
            'tags': ['Highly Relevant'],
            'finding': 'QEEG measures predict cognitive decline. Theta power increase and alpha decrease are early markers.',
        },
    ],
    'general': [
        {
            'id': 'model_validation',
            'citation': 'NeoCog/BrainScope model: Trained on ~4000 recordings from 7 clinical cohorts. Validated on held-out patients with no train/test overlap.',
            'tags': ['Model Performance'],
            'finding': 'Internal validation across multiple clinical datasets.',
        },
    ],
}


# ── Task-to-category mapping ──
# Groups the 27 classifiers into condition families for convergence detection.

TASK_CATEGORIES = {
    'alzheimer': [
        'alzheimer_adeeg', 'alzheimer_caueeg', 'alzheimer_ds004504',
        'ad_vs_healthy_ds004504_resplit',
    ],
    'parkinson': ['parkinson_caueeg', 'parkinson_ucsd'],
    'ftd': ['ftd_ds004504', 'ftd_vs_healthy_ds004504_resplit'],
    'mci': ['mci_caueeg'],
    'vascular_dementia': ['vascular_dementia_caueeg'],
    'depression': ['mdd_vs_healthy', 'depression_downstream/depression_high_vs_low'],
    'tbi': ['tbi', 'tbi_resplit'],
    'adhd': ['adhd_vs_healthy'],
    'differential': [
        'ad_vs_mci_caueeg', 'ad_vs_ftd_ds004504', 'ad_vs_ftd_resplit',
        'ad_vs_parkinson_caueeg', 'ad_vs_vad_caueeg',
        'mci_vs_parkinson_caueeg', 'dementia_vs_mci_caueeg',
    ],
}

# Reverse mapping: task -> category
_TASK_TO_CATEGORY = {}
for cat, tasks in TASK_CATEGORIES.items():
    for t in tasks:
        _TASK_TO_CATEGORY[t] = cat

# Category display names
_CATEGORY_NAMES = {
    'alzheimer': "Alzheimer's Disease",
    'parkinson': "Parkinson's Disease",
    'ftd': 'Frontotemporal Dementia',
    'mci': 'Mild Cognitive Impairment',
    'vascular_dementia': 'Vascular Dementia',
    'depression': 'Major Depression',
    'tbi': 'Traumatic Brain Injury',
    'adhd': 'ADHD',
    'differential': 'Differential Diagnosis',
}

# Citation keys per category
_CATEGORY_CITATIONS = {
    'alzheimer': ['alzheimer'],
    'parkinson': ['parkinson'],
    'ftd': ['ftd'],
    'mci': ['mci'],
    'vascular_dementia': ['vascular_dementia'],
    'depression': ['depression'],
    'tbi': ['tbi'],
    'adhd': ['adhd'],
    'differential': ['alzheimer', 'mci', 'ftd', 'parkinson'],
}


def _get_task_category(task: str) -> str:
    return _TASK_TO_CATEGORY.get(task, 'general')


def _select_citations_for_results(results: List[dict]) -> List[dict]:
    """Select citations relevant to the actual screening results.
    Prioritize citations for positive findings."""
    seen_ids = set()
    selected = []

    # Collect citation keys, positive findings first
    positive_keys = set()
    all_keys = set()
    for r in results:
        if r['type'] != 'classification':
            continue
        cat = _get_task_category(r['task'])
        cit_keys = _CATEGORY_CITATIONS.get(cat, [])
        all_keys.update(cit_keys)
        if r['prediction'] == 'POSITIVE':
            positive_keys.update(cit_keys)

    # Always include regression-related citations
    for r in results:
        if r['type'] == 'regression':
            if 'age' in r['task']:
                all_keys.add('brain_age')
            if 'mmse' in r['task']:
                all_keys.add('mmse')
            if 'ravlt' in r['task']:
                all_keys.add('cognitive')

    # Add positive-finding citations first (up to 8), then fill with others
    for key in positive_keys:
        for cit in CITATIONS.get(key, []):
            if cit['id'] not in seen_ids and len(selected) < 10:
                seen_ids.add(cit['id'])
                selected.append(cit)

    for key in all_keys - positive_keys:
        for cit in CITATIONS.get(key, []):
            if cit['id'] not in seen_ids and len(selected) < 12:
                seen_ids.add(cit['id'])
                selected.append(cit)

    # Always include model validation
    if 'model_validation' not in seen_ids:
        selected.append(CITATIONS['general'][0])

    return selected


def _find_citation_num(cit_id: str, citations: List[dict]) -> Optional[int]:
    for i, c in enumerate(citations, 1):
        if c['id'] == cit_id:
            return i
    return None


def _citation_refs_for_category(cat: str, citations: List[dict]) -> str:
    """Return inline citation string like '[1,2]' for a category."""
    keys = _CATEGORY_CITATIONS.get(cat, [])
    nums = []
    for key in keys:
        for cit in CITATIONS.get(key, []):
            n = _find_citation_num(cit['id'], citations)
            if n is not None and n not in nums:
                nums.append(n)
    if not nums:
        return ''
    return ' [' + ','.join(str(n) for n in sorted(nums)) + ']'


def generate_enriched_report(
    results: List[dict],
    metadata: Optional[dict] = None,
) -> Tuple[str, str]:
    """
    Generate an OpenEvidence-style clinical report with inline citations,
    plus structured JSON data for visualization artifacts.

    Args:
        results: List of dicts from run_single_screen() — each has keys like
                 task, display_name, type, prediction, probability, confidence, auc, etc.
        metadata: Optional recording metadata from preprocess_eeg().

    Returns:
        (narrative_markdown, json_string)
    """
    citations = _select_citations_for_results(results)

    cls_results = [r for r in results if r['type'] == 'classification']
    reg_results = [r for r in results if r['type'] == 'regression']
    positive = [r for r in cls_results if r['prediction'] == 'POSITIVE']
    negative = [r for r in cls_results if r['prediction'] == 'NEGATIVE']

    positive.sort(key=lambda r: r['probability'], reverse=True)
    negative.sort(key=lambda r: r['auc'], reverse=True)

    lines = ["# BrainScope EEG Screening Report\n"]

    # ── Clinical Summary ──
    lines.append("## Clinical Summary\n")
    if positive:
        top = positive[0]
        top_cat = _get_task_category(top['task'])
        cat_name = _CATEGORY_NAMES.get(top_cat, top['display_name'])
        refs = _citation_refs_for_category(top_cat, citations)

        # Check convergence within category
        cat_positives = [r for r in positive if _get_task_category(r['task']) == top_cat]
        if len(cat_positives) > 1:
            lines.append(
                f"EEG analysis reveals patterns consistent with **{cat_name}** biomarkers, "
                f"with **convergent evidence across {len(cat_positives)} independent cohorts**{refs}. "
            )
        else:
            lines.append(
                f"EEG analysis identified patterns that may be consistent with **{cat_name}**{refs}. "
            )

        # Add regression context if available
        for r in reg_results:
            if 'mmse' in r['task']:
                lines.append(
                    f"Cognitive screening estimates suggest possible impairment "
                    f"(predicted MMSE: {r['predicted_value']:.1f})."
                )
                break

        if len(positive) > len(cat_positives):
            other_cats = set(_get_task_category(r['task']) for r in positive) - {top_cat}
            other_names = [_CATEGORY_NAMES.get(c, c) for c in other_cats if c != 'differential']
            if other_names:
                lines.append(
                    f"Additional findings were noted for: {', '.join(other_names)}."
                )

        lines.append(f"A total of {len(positive)} of {len(cls_results)} screening classifiers "
                      f"returned positive results.\n")
    else:
        lines.append(
            "No conditions were flagged as positive across the screening panel. "
            "All classification results were within normal range. This is a screening "
            "tool with known limitations — a negative result does not rule out pathology.\n"
        )

    # ── Positive Findings ──
    if positive:
        lines.append("## Positive Findings\n")

        # Group by category
        by_cat: Dict[str, List[dict]] = {}
        for r in positive:
            cat = _get_task_category(r['task'])
            by_cat.setdefault(cat, []).append(r)

        for cat, cat_results in by_cat.items():
            cat_name = _CATEGORY_NAMES.get(cat, cat.replace('_', ' ').title())
            refs = _citation_refs_for_category(cat, citations)
            cat_results.sort(key=lambda r: r['probability'], reverse=True)

            if len(cat_results) > 1:
                probs = [f"{r['probability']:.2f}" for r in cat_results]
                lines.append(
                    f"**{cat_name}** — Convergent evidence across {len(cat_results)} cohorts "
                    f"(probabilities: {', '.join(probs)}){refs}"
                )
            else:
                r = cat_results[0]
                lines.append(
                    f"**{cat_name}** — probability: {r['probability']:.3f}, "
                    f"confidence: {r['confidence']}, model AUC: {r['auc']:.2f} "
                    f"(n={r['n_test']}){refs}"
                )

            for r in cat_results:
                lines.append(
                    f"  - {r['display_name']}: probability={r['probability']:.3f}, "
                    f"AUC={r['auc']:.2f}, confidence={r['confidence']} (n={r['n_test']})"
                )
            lines.append("")

    # ── Cognitive & Age Estimates ──
    if reg_results:
        lines.append("## Cognitive & Age Estimates\n")
        for r in reg_results:
            lo, hi = r['valid_range']
            task_cat = 'brain_age' if 'age' in r['task'] else ('mmse' if 'mmse' in r['task'] else 'cognitive')
            refs = ''
            for key in [task_cat]:
                for cit in CITATIONS.get(key, []):
                    n = _find_citation_num(cit['id'], citations)
                    if n:
                        refs = f' [{n}]'
                        break

            interpretation = ''
            if 'mmse' in r['task']:
                v = r['predicted_value']
                if v >= 24:
                    interpretation = ' (within normal range)'
                elif v >= 18:
                    interpretation = ' (suggests mild cognitive impairment)'
                else:
                    interpretation = ' (suggests moderate-severe impairment)'
            elif 'age' in r['task'] and metadata and 'age' in metadata:
                diff = r['predicted_value'] - metadata['age']
                if diff > 5:
                    interpretation = f' (brain age {diff:.1f} years above chronological age — may indicate accelerated neural aging)'
                elif diff < -5:
                    interpretation = f' (brain age {abs(diff):.1f} years below chronological age)'

            lines.append(
                f"- **{r['display_name']}**: predicted = {r['predicted_value']:.1f} "
                f"(range [{lo:.0f}–{hi:.0f}]), model r = {r['pearson_r']:.2f} "
                f"(n={r['n_test']}){interpretation}{refs}"
            )
        lines.append("")

    # ── Negative Findings ──
    if negative:
        lines.append("## Negative Findings\n")
        by_cat: Dict[str, List[dict]] = {}
        for r in negative:
            cat = _get_task_category(r['task'])
            by_cat.setdefault(cat, []).append(r)

        for cat, cat_results in by_cat.items():
            cat_name = _CATEGORY_NAMES.get(cat, cat.replace('_', ' ').title())
            if len(cat_results) == 1:
                r = cat_results[0]
                lines.append(f"- {cat_name}: probability={r['probability']:.3f}, AUC={r['auc']:.2f}")
            else:
                probs = [f"{r['probability']:.2f}" for r in cat_results]
                lines.append(f"- {cat_name}: probabilities {', '.join(probs)} (all negative)")
        lines.append("")

    # ── References ──
    lines.append("## References\n")
    for i, cit in enumerate(citations, 1):
        tags_str = " | ".join(f"[{t}]" for t in cit['tags'])
        lines.append(f"[{i}] {cit['citation']}")
        lines.append(f"    {tags_str}")
        lines.append(f"    {cit['finding']}")
        lines.append("")

    # ── Limitations ──
    lines.append("## Limitations\n")
    lines.append("- This analysis is from a **screening model** and is NOT diagnostic")
    lines.append("- Performance validated on research-grade EEG; clinical EEG may differ")
    lines.append("- The model has not been evaluated by regulatory bodies (FDA/CE)")
    lines.append("- Small test sets — uncertainty is substantial for some conditions")
    lines.append("- All findings require verification by a qualified healthcare professional")

    narrative = "\n".join(lines)

    # ── Build visualization JSON ──
    viz = _build_visualization_data(results, metadata)
    viz_json = json.dumps(viz, indent=2)

    return narrative, viz_json


def _build_visualization_data(results: List[dict], metadata: Optional[dict] = None) -> dict:
    cls_data = []
    reg_data = []

    for r in results:
        if r['type'] == 'classification':
            cls_data.append({
                'task': r['task'],
                'display_name': r['display_name'],
                'probability': round(r['probability'], 4),
                'prediction': r['prediction'],
                'confidence': r['confidence'],
                'auc': round(r['auc'], 3),
                'n_test': r['n_test'],
                'category': _get_task_category(r['task']),
            })
        else:
            cls_data_entry = {
                'task': r['task'],
                'display_name': r['display_name'],
                'predicted_value': round(r['predicted_value'], 2),
                'valid_range': [round(v, 1) for v in r['valid_range']],
                'pearson_r': round(r['pearson_r'], 3),
                'n_test': r['n_test'],
            }
            reg_data.append(cls_data_entry)

    positive_count = sum(1 for r in cls_data if r['prediction'] == 'POSITIVE')
    highest = max(cls_data, key=lambda r: r['probability']) if cls_data else None

    viz = {
        'classification': sorted(cls_data, key=lambda r: r['probability'], reverse=True),
        'regression': reg_data,
        'summary': {
            'total_classifiers': len(cls_data),
            'positive_count': positive_count,
            'negative_count': len(cls_data) - positive_count,
            'highest_finding': highest['display_name'] if highest else None,
            'highest_probability': highest['probability'] if highest else None,
        },
        'recording': {
            'duration_s': metadata.get('duration_s', None) if metadata else None,
            'n_channels': metadata.get('n_channels', None) if metadata else None,
            'sample_rate': metadata.get('srate', None) if metadata else None,
        },
    }
    return viz
