#!/usr/bin/env python3
"""Paired, source-cluster bootstrap for pseudo-reference agreement."""
import argparse
import json
import re
import string
from collections import defaultdict
from pathlib import Path

import numpy as np
from jiwer import process_characters, process_words

PUNCT = string.punctuation + '“”‘’…–—'
def norm(s):
    return re.sub(r'\s+', ' ', s.lower().translate(str.maketrans('', '', PUNCT))).strip()

def metrics(items, hyp_key):
    refs = [norm(x['reference']) for x in items]
    hyps = [norm(x[hyp_key]) for x in items]
    w = process_words(refs, hyps)
    c = process_characters(refs, hyps)
    return {
        'WER': w.wer, 'CER': c.cer,
        'S': w.substitutions, 'D': w.deletions, 'I': w.insertions,
        'reference_words': w.hits + w.substitutions + w.deletions,
        'character_errors': c.substitutions + c.deletions + c.insertions,
        'reference_characters': c.hits + c.substitutions + c.deletions,
    }

p = argparse.ArgumentParser()
p.add_argument('baseline', type=Path)
p.add_argument('candidate', type=Path)
p.add_argument('--samples', type=int, default=20000)
p.add_argument('--seed', type=int, default=20261129)
p.add_argument('--output', type=Path, default=Path('reports/vietsuperspeech-validation-0008-paired-analysis.json'))
a = p.parse_args()
x = json.loads(a.baseline.read_text()); y = json.loads(a.candidate.read_text())
if len(x['items']) != len(y['items']):
    raise SystemExit('item counts differ')
rows = []
for u, v in zip(x['items'], y['items']):
    if u.get('audio_id') != v.get('audio_id') or u.get('speaker_id') != v.get('speaker_id'):
        raise SystemExit('sample order or source-cluster IDs differ')
    if norm(u['reference']) != norm(v['reference']):
        raise SystemExit('reference mismatch')
    rows.append({'source_cluster': u['speaker_id'], 'reference': u['reference'],
                 'baseline': u['hypothesis'], 'candidate': v['hypothesis']})
base = metrics(rows, 'baseline'); cand = metrics(rows, 'candidate')
groups = defaultdict(list)
for z in rows: groups[z['source_cluster']].append(z)
ids = sorted(groups)
per_cluster = []
sufficient = []
for cid in ids:
    g = groups[cid]
    m0 = metrics(g, 'baseline'); m1 = metrics(g, 'candidate')
    per_cluster.append((m0, m1, sum(norm(z['baseline']) != norm(z['candidate']) for z in g)))
    sufficient.append([m0['S']+m0['D']+m0['I'], m0['reference_words'], m0['character_errors'], m0['reference_characters'],
                       m1['S']+m1['D']+m1['I'], m1['reference_words'], m1['character_errors'], m1['reference_characters']])
arr = np.asarray(sufficient, dtype=np.int64)
rng = np.random.default_rng(a.seed)
draw = rng.integers(0, len(ids), size=(a.samples, len(ids)))
t = arr[draw].sum(axis=1)
dw = t[:,4] / t[:,5] - t[:,0] / t[:,1]
dc = t[:,6] / t[:,7] - t[:,2] / t[:,3]
macro_base = float(np.mean([m0['WER'] for m0, _, _ in per_cluster]))
macro_cand = float(np.mean([m1['WER'] for _, m1, _ in per_cluster]))
cluster_wer = [m1['WER'] - m0['WER'] for m0, m1, _ in per_cluster]
cluster_cer = [m1['CER'] - m0['CER'] for m0, m1, _ in per_cluster]
out = {
    'dataset': 'VietSuperSpeech validation; pseudo-reference agreement only',
    'normalization': 'lowercase, punctuation stripped, whitespace collapsed; digits preserved',
    'bootstrap_unit': 'source video cluster (opaque SHA-256-derived ID)',
    'n': len(rows), 'source_clusters': len(ids),
    'cluster_size_min': min(len(groups[i]) for i in ids),
    'cluster_size_max': max(len(groups[i]) for i in ids),
    'bootstrap_replicates': a.samples, 'bootstrap_seed': a.seed,
    'baseline': base, 'candidate': cand,
    'delta_candidate_minus_baseline': {
        'WER': cand['WER']-base['WER'],
        'WER_95pct_CI': np.percentile(dw, [2.5,97.5]).tolist(),
        'CER': cand['CER']-base['CER'],
        'CER_95pct_CI': np.percentile(dc, [2.5,97.5]).tolist(),
        'probability_candidate_lower_WER': float(np.mean(dw < 0)),
        'probability_candidate_lower_CER': float(np.mean(dc < 0)),
    },
    'speaker_macro_WER': {'baseline': macro_base, 'candidate': macro_cand, 'delta': macro_cand-macro_base},
    'source_cluster_direction_counts': {
        'WER_better_worse_same': [sum(d<0 for d in cluster_wer), sum(d>0 for d in cluster_wer), sum(d==0 for d in cluster_wer)],
        'CER_better_worse_same': [sum(d<0 for d in cluster_cer), sum(d>0 for d in cluster_cer), sum(d==0 for d in cluster_cer)],
    },
    'changed_hypotheses': sum(norm(z['baseline']) != norm(z['candidate']) for z in rows),
    'limitations': [
        'Transcripts are pseudo-labels from Zipformer-30M-RNNT-6000h, not human-verified references.',
        'Results estimate agreement with pseudo-labels and are not human-reference accuracy or broad generalization evidence.',
        'Source-video clusters approximate dependence; speaker identities are unavailable.',
        'Paper states non-commercial research use; no audio or transcript should be redistributed.',
        'No tuning or candidate selection may use this validation result.'
    ]
}
a.output.parent.mkdir(parents=True, exist_ok=True)
a.output.write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n')
print(json.dumps(out, ensure_ascii=False, indent=2))
