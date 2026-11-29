#!/usr/bin/env python3
"""Create a tiny, reversible joiner-token-prior intervention from train-only counts."""
import argparse, json, re, string
from collections import Counter
from pathlib import Path

import sentencepiece as spm
import torch

def norm(s):
    return re.sub(r"\s+", " ", s.lower().translate(str.maketrans("", "", string.punctuation + "“”‘’…–—"))).strip().upper()

def main():
    p=argparse.ArgumentParser();p.add_argument('--train-run',type=Path,default=Path('reports/fleurs-train-subset-pytorch-baseline.json'));p.add_argument('--tokenizer',type=Path,default=Path('gipformer1.5-68M-rnnt/bpe.model'));p.add_argument('--alpha',type=float,default=.05);p.add_argument('--smoothing',type=float,default=10);p.add_argument('--clip',type=float,default=.1);p.add_argument('--output',type=Path,default=Path('patches/token-prior-a005.pt'));p.add_argument('--stats',type=Path,default=Path('patches/token-prior-a005.json'));a=p.parse_args()
    run=json.loads(a.train_run.read_text());sp=spm.SentencePieceProcessor(model_file=str(a.tokenizer));v=sp.vocab_size();ref=Counter();hyp=Counter()
    for item in run['items']:
        ref.update(sp.encode(norm(item['reference']),out_type=int));hyp.update(sp.encode(norm(item['hypothesis']),out_type=int))
    beta=a.smoothing;delta=torch.zeros(v,dtype=torch.float32)
    for i in range(3,v):
        delta[i]=torch.log(torch.tensor((ref[i]+beta)/(hyp[i]+beta)))
    # Remove an arbitrary shared logit offset; it has no effect under softmax.
    delta[3:]-=delta[3:].mean();delta=(a.alpha*delta).clamp(-a.clip,a.clip);delta[:3]=0
    a.output.parent.mkdir(parents=True,exist_ok=True);torch.save(delta,a.output)
    changed=[{'id':i,'piece':sp.id_to_piece(i),'ref_count':ref[i],'hyp_count':hyp[i],'delta':float(delta[i])} for i in range(3,v) if delta[i]!=0]
    stats={'method':'smoothed reference-vs-hypothesis BPE token prior log-ratio','train_run':str(a.train_run),'examples':run['examples'],'alpha':a.alpha,'smoothing':beta,'clip':a.clip,'vocab_size':v,'nonblank_tokens_changed':len(changed),'l2':float(delta.norm()),'max_abs':float(delta.abs().max()),'changed_tokens_top_by_abs':sorted(changed,key=lambda x:abs(x['delta']),reverse=True)[:40]}
    a.stats.write_text(json.dumps(stats,ensure_ascii=False,indent=2)+'\n');print(json.dumps(stats,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
