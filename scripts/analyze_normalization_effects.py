#!/usr/bin/env python3
"""Attribute paired ASR metric deltas to case, punctuation, and lexical normalization."""
import argparse,json,re,string
from pathlib import Path
from rapidfuzz.distance import Levenshtein

def transform(s, mode):
 if mode=='raw': return re.sub(r'\s+',' ',s).strip()
 if mode=='lower_only': return re.sub(r'\s+',' ',s.lower()).strip()
 if mode=='punctuation_only': return re.sub(r'\s+',' ',s.translate(str.maketrans('','',''.join(string.punctuation)+'“”‘’…–—'))).strip()
 if mode=='normalized': return re.sub(r'\s+',' ',s.lower().translate(str.maketrans('','',''.join(string.punctuation)+'“”‘’…–—'))).strip()
 raise ValueError(mode)
def errors(ref,hyp,mode):
 r=transform(ref,mode);h=transform(hyp,mode)
 return (Levenshtein.distance(r.split(),h.split()),max(1,len(r.split())),Levenshtein.distance(r,h),max(1,len(r)))
def score(rows, hypothesis_key, mode):
 sums=[0,0,0,0]
 for x in rows:
  e=errors(x['reference'],x[hypothesis_key],mode)
  sums=[a+b for a,b in zip(sums,e)]
 return {'WER':sums[0]/sums[1],'CER':sums[2]/sums[3]}
def main():
 p=argparse.ArgumentParser();p.add_argument('baseline',type=Path);p.add_argument('candidate',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 b=json.loads(a.baseline.read_text());c=json.loads(a.candidate.read_text())
 if [x['filename'] for x in b['items']] != [x['filename'] for x in c['items']]: raise ValueError('unaligned items')
 rows=[{'filename':x['filename'],'reference':x['reference'],'baseline':x['hypothesis'],'candidate':y['hypothesis']} for x,y in zip(b['items'],c['items'])]
 modes=['raw','lower_only','punctuation_only','normalized']; out={'baseline':str(a.baseline),'candidate':str(a.candidate),'examples':len(rows),'hypotheses_changed':sum(x['baseline']!=x['candidate'] for x in rows),'metrics':{}}
 for mode in modes:
  sb=score(rows,'baseline',mode);sc=score(rows,'candidate',mode)
  out['metrics'][mode]={'baseline':sb,'candidate':sc,'delta_candidate_minus_baseline':{'WER':sc['WER']-sb['WER'],'CER':sc['CER']-sb['CER']}}
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');print(json.dumps(out['metrics'],indent=2))
if __name__=='__main__':main()
