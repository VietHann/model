#!/usr/bin/env python3
"""Produce auditable token-level ASR error summaries from a saved run."""
import argparse,json,re,string
from collections import Counter
from pathlib import Path
from rapidfuzz.distance import Levenshtein

def norm(s):
    return re.sub(r"\s+"," ",s.lower().translate(str.maketrans("","",string.punctuation+"“”‘’…–—"))).strip()

def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--output',type=Path,default=Path('reports/error-analysis.json'));p.add_argument('--top',type=int,default=40);a=p.parse_args()
    data=json.loads(a.run.read_text()); ins=Counter(); dels=Counter(); subs=Counter(); rows=[]
    for ex in data['items']:
        ref=norm(ex['reference']).split(); hyp=norm(ex['hypothesis']).split(); w,c=0,0
        for tag,i1,i2,j1,j2 in Levenshtein.opcodes(ref,hyp):
            if tag=='insert': ins.update(hyp[j1:j2]); w+=j2-j1
            elif tag=='delete': dels.update(ref[i1:i2]); w+=i2-i1
            elif tag=='replace':
                for x,y in zip(ref[i1:i2],hyp[j1:j2]): subs[(x,y)]+=1; w+=1
                w+=abs((i2-i1)-(j2-j1))
            c+=0 if tag=='equal' else max(i2-i1,j2-j1)
        if w or c:
            rows.append({'filename':ex['filename'],'speaker_id':ex['speaker_id'],'word_errors':w,'reference':ex['reference'],'hypothesis':ex['hypothesis']})
    out={'run':str(a.run),'examples':len(data['items']),'WER':data['WER'],'CER':data['CER'],'inserted_tokens':ins.most_common(a.top),'deleted_tokens':dels.most_common(a.top),'substitution_pairs':[[list(k),v] for k,v in subs.most_common(a.top)],'highest_error_examples':sorted(rows,key=lambda x:x['word_errors'],reverse=True)[:a.top]}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='highest_error_examples'},ensure_ascii=False,indent=2));print('Saved',a.output)
if __name__=='__main__':main()
