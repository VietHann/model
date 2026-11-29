#!/usr/bin/env python3
"""Paired DNU-ASR-v1.1 scoring with efficient speaker-cluster bootstrap."""
import argparse, importlib.util, json
from collections import defaultdict
from pathlib import Path
import numpy as np
from jiwer import process_characters, process_words

spec=importlib.util.spec_from_file_location('dnu_norm','datasets/manifests/dnu_text_normalize_v11.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
normalize_text_v11=mod.normalize_text_v11
p=argparse.ArgumentParser();p.add_argument('baseline',type=Path);p.add_argument('candidate',type=Path);p.add_argument('--samples',type=int,default=20000);p.add_argument('--seed',type=int,default=20261129);p.add_argument('--output',type=Path,default=Path('reports/dnu-vispeech-test-0008-official-v11-comparison.json'));a=p.parse_args()
b=json.loads(a.baseline.read_text());c=json.loads(a.candidate.read_text())
if len(b['items'])!=len(c['items']):raise SystemExit('item count mismatch')
rows=[]
for x,y in zip(b['items'],c['items']):
 if x.get('audio_id')!=y.get('audio_id') or x.get('filename')!=y.get('filename') or x.get('speaker_id')!=y.get('speaker_id'):raise SystemExit('ordered item IDs/speakers mismatch')
 ref=normalize_text_v11(x['reference'])
 if normalize_text_v11(y['reference'])!=ref:raise SystemExit('reference mismatch')
 rows.append({'audio_id':x['audio_id'],'speaker_id':x['speaker_id'],'duration':float(x['duration']),'ref':ref,'baseline':normalize_text_v11(x['hypothesis']),'candidate':normalize_text_v11(y['hypothesis'])})

def metrics(rs,key):
 refs=[r['ref'] for r in rs];hyps=[r[key] for r in rs]
 w=process_words(refs,hyps);ch=process_characters(refs,hyps)
 return {'WER':w.wer,'CER':ch.cer,'substitutions':w.substitutions,'deletions':w.deletions,'insertions':w.insertions,'reference_words':w.hits+w.substitutions+w.deletions,'reference_characters':ch.hits+ch.substitutions+ch.deletions,'character_errors':ch.substitutions+ch.deletions+ch.insertions}
speakers=sorted({r['speaker_id'] for r in rows});by_s={s:[r for r in rows if r['speaker_id']==s] for s in speakers}
base=metrics(rows,'baseline');cand=metrics(rows,'candidate');per=[];counts=[]
for s in speakers:
 sub=by_s[s];m0=metrics(sub,'baseline');m1=metrics(sub,'candidate')
 per.append({'speaker_id':s,'utterances':len(sub),'baseline':m0,'candidate':m1,'delta_WER':m1['WER']-m0['WER'],'delta_CER':m1['CER']-m0['CER'],'changed_hypotheses':sum(r['baseline']!=r['candidate'] for r in sub)})
 counts.append([m0['substitutions']+m0['deletions']+m0['insertions'],m0['reference_words'],m0['character_errors'],m0['reference_characters'],m1['substitutions']+m1['deletions']+m1['insertions'],m1['reference_words'],m1['character_errors'],m1['reference_characters']])
counts=np.asarray(counts,dtype=np.float64);rng=np.random.default_rng(a.seed);draw=rng.integers(0,len(speakers),size=(a.samples,len(speakers)));t=counts[draw].sum(axis=1)
wer0=t[:,0]/t[:,1];cer0=t[:,2]/t[:,3];wer1=t[:,4]/t[:,5];cer1=t[:,6]/t[:,7];dw=wer1-wer0;dc=cer1-cer0
bootstrap={'WER_95pct_CI':np.percentile(dw,[2.5,97.5]).tolist(),'CER_95pct_CI':np.percentile(dc,[2.5,97.5]).tolist(),'probability_candidate_lower_WER':float(np.mean(dw<0)),'probability_candidate_lower_CER':float(np.mean(dc<0))}
buckets=[]
for label,lo,hi in [('<5s',0,5),('5-10s',5,10),('10-15s',10,15),('>=15s',15,float('inf'))]:
 sub=[r for r in rows if lo<=r['duration']<hi]
 if sub:buckets.append({'bucket':label,'utterances':len(sub),'baseline':metrics(sub,'baseline'),'candidate':metrics(sub,'candidate')})
out={'dataset':'DNU-ViSpeech DNU-ASR-v1.1 final test','scoring':'official DNU-ASR-v1.1 normalize_text_v11 on reference and hypothesis; jiwer word/character alignment','n':len(rows),'speaker_clusters':len(speakers),'bootstrap_replicates':a.samples,'bootstrap_seed':a.seed,'baseline':base,'candidate':cand,'delta_candidate_minus_baseline':{'WER':cand['WER']-base['WER'],'CER':cand['CER']-base['CER'],**bootstrap},'changed_hypotheses':sum(r['baseline']!=r['candidate'] for r in rows),'speaker_macro_WER':{'baseline':float(np.mean([x['baseline']['WER'] for x in per])),'candidate':float(np.mean([x['candidate']['WER'] for x in per]))},'per_speaker':per,'duration_buckets':buckets,'limitations':['Only four speaker clusters; cluster-bootstrap intervals are low-resolution.','Test combines unseen-speaker and recording-configuration shift; these factors are confounded.','This is one final evaluation of the frozen candidate, not evidence of broad generalization.']}
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');print(json.dumps(out,ensure_ascii=False,indent=2))
