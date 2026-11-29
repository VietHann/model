#!/usr/bin/env python3
"""Extract a reproducible speaker-disjoint discovery cohort from FLEURS train."""
import argparse, csv, hashlib, json, random, tarfile
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('--tsv',type=Path,default=Path('datasets/fleurs_vi/train.tsv'))
p.add_argument('--archive',type=Path,default=Path('/tmp/fleurs-vi-train.tar.gz'))
p.add_argument('--audio-dir',type=Path,default=Path('datasets/fleurs_vi/discovery_fresh/audio'))
p.add_argument('--manifest',type=Path,default=Path('datasets/manifests/fleurs-vi-discovery-fresh-20261130.jsonl'))
p.add_argument('--speakers',type=int,default=30)
p.add_argument('--per-speaker',type=int,default=2)
p.add_argument('--seed',type=int,default=20261130)
a=p.parse_args()
used_speakers=set(); used_files=set()
for path in Path('datasets/manifests').glob('*.jsonl'):
 for line in path.read_text().splitlines():
  if line.strip():
   row=json.loads(line); used_speakers.add(str(row.get('speaker_id'))); used_files.add(row.get('filename'))
rows=list(csv.reader(a.tsv.open(encoding='utf-8'),delimiter='\t'))
by={}
for r in rows:
 if len(r)>=7 and str(r[0]) not in used_speakers and r[1] not in used_files:
  by.setdefault(str(r[0]),[]).append(r)
eligible=sorted(s for s,v in by.items() if len(v)>=a.per_speaker)
if len(eligible)<a.speakers: raise RuntimeError(f'only {len(eligible)} eligible speakers')
rng=random.Random(a.seed); speakers=sorted(rng.sample(eligible,a.speakers))
selected=[]
for s in speakers:
 selected.extend(sorted(rng.sample(by[s],a.per_speaker),key=lambda x:x[1]))
# Path-indexed extraction avoids unpacking unrelated recordings.
wanted={'train/'+r[1]:r for r in selected}; found=set(); a.audio_dir.mkdir(parents=True,exist_ok=True)
with tarfile.open(a.archive,'r:gz') as tf:
 for member in tf:
  if member.name in wanted:
   src=tf.extractfile(member)
   if src is None: raise RuntimeError(f'cannot read {member.name}')
   data=src.read(); dest=a.audio_dir/Path(member.name).name; dest.write_bytes(data)
   row=wanted[member.name]
   found.add(member.name)
   rowdict={'audio':str(dest.resolve()),'filename':row[1],'speaker_id':str(row[0]),'reference':row[2],
    'normalized_reference':row[3],'duration_samples':int(row[5]),'gender':row[6],
    'dataset':'google/fleurs','config':'vi_vn','source_split':'train','evaluation_role':'fresh speaker-disjoint discovery',
    'license':'CC-BY-4.0','selection_seed':a.seed,'audio_sha256':hashlib.sha256(data).hexdigest()}
   wanted[member.name]=rowdict
if found!=set(wanted): raise RuntimeError(f'missing archive entries: {sorted(set(wanted)-found)[:5]}')
a.manifest.parent.mkdir(parents=True,exist_ok=True)
a.manifest.write_text(''.join(json.dumps(wanted[k],ensure_ascii=False)+'\n' for k in sorted(wanted)))
actual=[wanted[k] for k in wanted]
assert len(actual)==a.speakers*a.per_speaker
assert len({r['speaker_id'] for r in actual})==a.speakers
assert not ({r['speaker_id'] for r in actual}&used_speakers)
print(json.dumps({'manifest':str(a.manifest),'examples':len(actual),'speakers':len({r['speaker_id'] for r in actual}),'prior_speaker_overlap':[],'prior_file_overlap':[],'audio_bytes':sum((a.audio_dir/r['filename']).stat().st_size for r in actual),'seed':a.seed,'test_split_accessed':False},indent=2))
