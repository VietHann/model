#!/usr/bin/env python3
"""Create an aggregate-only summary from paired frozen 0040 FLEURS test runs."""
import argparse, hashlib, json
from pathlib import Path
from collections import Counter

from jiwer import cer, process_words

p=argparse.ArgumentParser()
p.add_argument('baseline',type=Path); p.add_argument('candidate',type=Path)
p.add_argument('--bootstrap',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
p.add_argument('--tsv',type=Path,required=True); p.add_argument('--archive',type=Path,required=True); p.add_argument('--manifest',type=Path,required=True); p.add_argument('--audio-dir',type=Path,required=True)
a=p.parse_args()
b=json.loads(a.baseline.read_text()); c=json.loads(a.candidate.read_text()); boot=json.loads(a.bootstrap.read_text())
bi,ci=b['items'],c['items']
if [r['filename'] for r in bi] != [r['filename'] for r in ci]: raise ValueError('Runs not paired')
if [r['speaker_id'] for r in bi] != [r['speaker_id'] for r in ci]: raise ValueError('Speaker clusters differ')
if len(bi)!=857 or len({r['speaker_id'] for r in bi})!=347: raise ValueError('Unexpected official test coverage')
refs=[r['reference'].lower() for r in bi]
# Match the registered punctuation and whitespace normalization.
import re,string
def norm(s): return re.sub(r'\s+',' ',s.lower().translate(str.maketrans('','',string.punctuation+'“”‘’…–—'))).strip()
refs=[norm(x) for x in refs]; bh=[norm(r['hypothesis']) for r in bi]; ch=[norm(r['hypothesis']) for r in ci]
bw=process_words(refs,bh); cw=process_words(refs,ch)
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
files=sorted(a.audio_dir.glob('*.wav'))
h=hashlib.sha256()
for f in files: h.update(f.name.encode()); h.update(bytes.fromhex(sha(f)))
report={
 'experiment_id':'0040-frozen-0008-fleurs-official-test',
 'dataset':'google/fleurs vi_vn official test', 'revision':'70bb2e84b976b7e960aa89f1c648e09c59f894dd','license':'CC-BY-4.0',
 'source_integrity':{'test_tsv_sha256':sha(a.tsv),'archive_sha256':sha(a.archive),'audio_files':len(files),'audio_collection_sha256_sorted_filename_and_file_sha256':h.hexdigest(),'local_manifest_sha256':sha(a.manifest)},
 'sample':{'utterances':len(bi),'speaker_clusters':len(set(str(r['speaker_id']) for r in bi)),'audio_seconds':b['audio_seconds']},
 'normalization':'lowercase, punctuation stripped, whitespace collapsed; digits preserved',
 'parent':{'WER':bw.wer,'CER':cer(refs,bh),'substitutions':bw.substitutions,'deletions':bw.deletions,'insertions':bw.insertions},
 'candidate_0008':{'WER':cw.wer,'CER':cer(refs,ch),'substitutions':cw.substitutions,'deletions':cw.deletions,'insertions':cw.insertions},
 'delta_candidate_minus_parent':{'WER':cw.wer-bw.wer,'WER_95pct_speaker_cluster_CI':boot['delta_candidate_minus_reference']['WER_95pct_CI'],'CER':cer(refs,ch)-cer(refs,bh),'CER_95pct_speaker_cluster_CI':boot['delta_candidate_minus_reference']['CER_95pct_CI'],'bootstrap_replicates':boot['replicates'],'bootstrap_seed':boot['seed']},
 'changed_hypotheses':sum(x['hypothesis']!=y['hypothesis'] for x,y in zip(bi,ci)),
 'limitations':['Complete official FLEURS test used once; do not tune on this split.','This is the same read-speech source as prior FLEURS experiments, not new-domain evidence.','Pretraining overlap is unknown.','WER point estimate is slightly worse while CER improves; candidate remains provisional.'],
 'retention':'Audio, TSV, transcript-bearing manifest, and per-item hypotheses remain local; only this aggregate report and source hashes are released.'
}
a.output.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
