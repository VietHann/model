#!/usr/bin/env python3
"""Paired VietMed result analysis using cluster-level sufficient statistics."""
import argparse,json,re,string
from collections import defaultdict
from pathlib import Path
import numpy as np
from jiwer import process_characters,process_words

p=argparse.ArgumentParser();p.add_argument('baseline',type=Path);p.add_argument('candidate',type=Path);p.add_argument('--samples',type=int,default=20000);p.add_argument('--seed',type=int,default=20261129);p.add_argument('--output',type=Path,default=Path('reports/vietmed-test-0008-paired-analysis.json'));a=p.parse_args()
x=json.loads(a.baseline.read_text());y=json.loads(a.candidate.read_text())
if len(x['items'])!=len(y['items']):raise SystemExit('item counts differ')
strip=string.punctuation+'“”‘’…–—'
def norm(s):return re.sub(r'\s+',' ',s.lower().translate(str.maketrans('','',strip))).strip()
rows=[]
for u,v in zip(x['items'],y['items']):
 if u.get('audio_id')!=v.get('audio_id') or u.get('speaker_id')!=v.get('speaker_id'):raise SystemExit('manifest ID mismatch')
 r=norm(u['reference']);
 if norm(v['reference'])!=r:raise SystemExit('reference mismatch')
 rows.append({'audio_id':u['audio_id'],'speaker_id':u['speaker_id'],'duration':float(u['duration']),'ref':r,'base':norm(u['hypothesis']),'cand':norm(v['hypothesis'])})
def metrics(sub,key):
 refs=[z['ref'] for z in sub];hyps=[z[key] for z in sub]
 w=process_words(refs,hyps);ch=process_characters(refs,hyps)
 return {'WER':w.wer,'CER':ch.cer,'S':w.substitutions,'D':w.deletions,'I':w.insertions,'reference_words':w.hits+w.substitutions+w.deletions,'character_errors':ch.substitutions+ch.deletions+ch.insertions,'reference_characters':ch.hits+ch.substitutions+ch.deletions}
ids=sorted({z['speaker_id'] for z in rows});groups={s:[z for z in rows if z['speaker_id']==s] for s in ids};per=[];sufficient=[]
for s in ids:
 g=groups[s];m0=metrics(g,'base');m1=metrics(g,'cand')
 per.append({'speaker_id':s,'utterances':len(g),'baseline':m0,'candidate':m1,'delta_WER':m1['WER']-m0['WER'],'delta_CER':m1['CER']-m0['CER'],'changed_hypotheses':sum(z['base']!=z['cand'] for z in g)})
 sufficient.append([m0['S']+m0['D']+m0['I'],m0['reference_words'],m0['character_errors'],m0['reference_characters'],m1['S']+m1['D']+m1['I'],m1['reference_words'],m1['character_errors'],m1['reference_characters']])
base=metrics(rows,'base');cand=metrics(rows,'cand');arr=np.asarray(sufficient,dtype=float);rng=np.random.default_rng(a.seed);draw=rng.integers(0,len(ids),size=(a.samples,len(ids)));t=arr[draw].sum(axis=1);dw=t[:,4]/t[:,5]-t[:,0]/t[:,1];dc=t[:,6]/t[:,7]-t[:,2]/t[:,3]
boot={'WER_95pct_CI':np.percentile(dw,[2.5,97.5]).tolist(),'CER_95pct_CI':np.percentile(dc,[2.5,97.5]).tolist(),'probability_candidate_lower_WER':float(np.mean(dw<0)),'probability_candidate_lower_CER':float(np.mean(dc<0))}
buckets=[]
for label,lo,hi in [('<5s',0,5),('5-10s',5,10),('10-15s',10,15),('>=15s',15,float('inf'))]:
 sub=[z for z in rows if lo<=z['duration']<hi]
 if sub:buckets.append({'bucket':label,'utterances':len(sub),'baseline':metrics(sub,'base'),'candidate':metrics(sub,'cand')})
out={'dataset':'VietMed current HF release test split','normalization':'lowercase, punctuation stripped, whitespace collapsed; digits preserved','n':len(rows),'speaker_clusters':len(ids),'cluster_size_min':min(map(len,groups.values())),'cluster_size_max':max(map(len,groups.values())),'bootstrap_replicates':a.samples,'bootstrap_seed':a.seed,'baseline':base,'candidate':cand,'delta_candidate_minus_baseline':{'WER':cand['WER']-base['WER'],'CER':cand['CER']-base['CER'],**boot},'changed_hypotheses':sum(z['base']!=z['cand'] for z in rows),'speaker_macro_WER':{'baseline':float(np.mean([z['baseline']['WER'] for z in per])),'candidate':float(np.mean([z['candidate']['WER'] for z in per]))},'per_speaker':per,'duration_buckets':buckets,'limitations':['This is an external medical-speech test split; not a clinical safety or deployment evaluation.','The dataset paper describes a speaker-disjoint test split and manual transcript review; current HF data card says transcript/audio mismatches were fixed in Oct 2026.','Dataset card declares MIT, but source data provenance remains a limitation inherent to the dataset.','Source speaker names, source utterance IDs, and ICD-10 fields were not retained in local manifests.']}
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');print(json.dumps(out,ensure_ascii=False,indent=2))
