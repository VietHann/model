#!/usr/bin/env python3
"""Paired cluster bootstrap comparing two saved evaluation runs."""
import argparse, json, re, string
from collections import defaultdict
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein

_processor = None
_normalization = "digit-preserving"


def norm(s):
    if _normalization == "spoken-number-proxy":
        s = _processor.process_vietnamese_text(s)
    elif _normalization == "raw":
        return s
    elif _normalization == "lower-only":
        return re.sub(r"\s+", " ", s.lower()).strip()
    return re.sub(r"\s+", " ", s.lower().translate(str.maketrans("", "", string.punctuation + "“”‘’…–—"))).strip()


def counts(ref, hyp):
    r, h = norm(ref).split(), norm(hyp).split()
    # Levenshtein distance gives total substitutions+insertions+deletions.
    word_errors = Levenshtein.distance(r, h)
    char_errors = Levenshtein.distance(norm(ref), norm(hyp))
    return word_errors, max(1, len(r)), char_errors, max(1, len(norm(ref)))


def main():
    global _processor, _normalization
    p=argparse.ArgumentParser()
    p.add_argument('reference_run',type=Path)
    p.add_argument('candidate_run',type=Path)
    p.add_argument('--samples',type=int,default=10000)
    p.add_argument('--seed',type=int,default=20261129)
    p.add_argument('--normalization',choices=['raw','lower-only','digit-preserving','spoken-number-proxy'],default='digit-preserving')
    p.add_argument('--output',type=Path,default=Path('reports/paired-bootstrap.json'))
    a=p.parse_args()
    _normalization = a.normalization
    if _normalization == "spoken-number-proxy":
        from vietnormalizer import VietnameseTextProcessor
        _processor = VietnameseTextProcessor()
    x=json.loads(a.reference_run.read_text()); y=json.loads(a.candidate_run.read_text())
    if len(x['items']) != len(y['items']): raise ValueError('run sample counts differ')
    if [i['filename'] for i in x['items']] != [i['filename'] for i in y['items']]: raise ValueError('sample order/IDs differ')
    groups=defaultdict(list)
    for rx,ry in zip(x['items'],y['items']):
        if rx['speaker_id'] != ry['speaker_id']: raise ValueError('speaker IDs differ')
        groups[rx['speaker_id']].append((counts(rx['reference'],rx['hypothesis']),counts(ry['reference'],ry['hypothesis'])))
    ids=list(groups); rng=np.random.default_rng(a.seed); dw=[]; dc=[]
    for _ in range(a.samples):
        pick=rng.integers(0,len(ids),len(ids)); sums=np.zeros(8,dtype=np.int64)
        for ix in pick:
            for cx,cy in groups[ids[ix]]:
                sums[0]+=cx[0]; sums[1]+=cx[1]; sums[2]+=cx[2]; sums[3]+=cx[3]
                sums[4]+=cy[0]; sums[5]+=cy[1]; sums[6]+=cy[2]; sums[7]+=cy[3]
        dw.append(sums[4]/sums[5]-sums[0]/sums[1]); dc.append(sums[6]/sums[7]-sums[2]/sums[3])
    def ci(v): return [float(q) for q in np.quantile(v,[.025,.975])]
    totals = np.zeros(8, dtype=np.int64)
    for group in groups.values():
        for cx, cy in group:
            totals += np.asarray([*cx, *cy], dtype=np.int64)
    point_delta_wer = totals[4] / totals[5] - totals[0] / totals[1]
    point_delta_cer = totals[6] / totals[7] - totals[2] / totals[3]
    out={"reference":str(a.reference_run),"candidate":str(a.candidate_run),"normalization":a.normalization,"bootstrap_unit":"speaker cluster","speaker_clusters":len(ids),"utterances":len(x['items']),"replicates":a.samples,"seed":a.seed,"delta_candidate_minus_reference":{"WER":float(point_delta_wer),"WER_95pct_CI":ci(dw),"CER":float(point_delta_cer),"CER_95pct_CI":ci(dc),"probability_candidate_lower_WER":float(np.mean(np.asarray(dw)<0))}}
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out,indent=2))

if __name__=='__main__': main()
