#!/usr/bin/env python3
"""Extract a deterministic speaker-disjoint subset from unused VIVOS train shards."""
import argparse,hashlib,json,random
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

p=argparse.ArgumentParser()
p.add_argument('shards',nargs='+',type=Path)
p.add_argument('--audio-dir',type=Path,default=Path('datasets/vivos_vi/fresh-speaker-audio'))
p.add_argument('--manifest',type=Path,default=Path('datasets/manifests/vivos-fresh-train-speakers-20261129.jsonl'))
p.add_argument('--speakers',type=int,default=20)
p.add_argument('--per-speaker',type=int,default=10)
p.add_argument('--seed',type=int,default=20261129)
a=p.parse_args()
used=set()
for mf in Path('datasets/manifests').glob('*.jsonl'):
 for line in mf.read_text().splitlines():
  if line.strip():
   x=json.loads(line)
   if str(x.get('speaker_id','')).startswith('VIVOSSPK'): used.add(str(x['speaker_id']))
tables={};by_speaker=defaultdict(list)
for shard in a.shards:
 if 'train-' not in shard.name or 'test-' in shard.name: raise ValueError(f'refuse non-train shard: {shard}')
 pf=pq.ParquetFile(shard); meta=pf.read(columns=['speaker_id','path','sentence']).to_pylist();tables[shard]= (pf,meta)
 for i,row in enumerate(meta):
  if row['speaker_id'] not in used: by_speaker[row['speaker_id']].append((shard,i,row))
eligible=sorted(s for s,rows in by_speaker.items() if len(rows)>=a.per_speaker)
if len(eligible)<a.speakers: raise RuntimeError(f'need {a.speakers} eligible speakers, found {len(eligible)}')
rng=random.Random(a.seed); chosen=sorted(rng.sample(eligible,a.speakers)); selected=[]
for speaker in chosen: selected.extend(rng.sample(by_speaker[speaker],a.per_speaker))
wanted={(str(shard),idx) for shard,idx,_ in selected}; extracted={}
for shard,(pf,metadata) in tables.items():
 rowbase=0
 for rg in range(pf.metadata.num_row_groups):
  n=pf.metadata.row_group(rg).num_rows
  local=[i for i in range(rowbase,rowbase+n) if (str(shard),i) in wanted]
  if local:
   blobs=pf.read_row_group(rg,columns=['audio']).column('audio').to_pylist()
   for i in local:
    obj=blobs[i-rowbase]
    if not obj or not obj.get('bytes'): raise RuntimeError(f'missing audio bytes: {shard} row {i}')
    extracted[(str(shard),i)]=obj['bytes']
  rowbase+=n
if set(extracted)!=wanted: raise RuntimeError(f'extracted {len(extracted)}/{len(wanted)} selected recordings')
a.audio_dir.mkdir(parents=True,exist_ok=True); entries=[]
for shard,idx,row in selected:
 blob=extracted[(str(shard),idx)]; filename=Path(row['path']).name; dest=a.audio_dir/filename
 if dest.exists(): raise RuntimeError(f'duplicate filename {filename}')
 dest.write_bytes(blob)
 entries.append({'audio':str(dest.resolve()),'filename':filename,'speaker_id':row['speaker_id'],'reference':row['sentence'],
  'dataset':'VIVOS v1.0','source_dataset':'duymanh1606/vietnamese_asr (HF mirror of AILAB/HCMUS VIVOS)',
  'source_split':'train','evaluation_role':'fresh speaker-disjoint external candidate check',
  'license':'CC-BY-NC-SA-4.0; academic/non-commercial use only','source_shard':shard.name,'source_row':idx,
  'selection_seed':a.seed,'audio_sha256':hashlib.sha256(blob).hexdigest()})
if len({x['speaker_id'] for x in entries})!=a.speakers or any(x['speaker_id'] in used for x in entries): raise RuntimeError('speaker disjointness invariant failed')
a.manifest.parent.mkdir(parents=True,exist_ok=True);a.manifest.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in entries))
print(json.dumps({'manifest':str(a.manifest),'examples':len(entries),'speakers':len({x['speaker_id'] for x in entries}),'speaker_ids':chosen,'prior_speaker_overlap':[],'archive_shards':[x.name for x in a.shards],'audio_bytes':sum(len(v) for v in extracted.values()),'test_shard_accessed':False,'seed':a.seed},ensure_ascii=False,indent=2))
