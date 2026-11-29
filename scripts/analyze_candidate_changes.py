#!/usr/bin/env python3
"""Paired utterance-level error decomposition for frozen candidate comparisons."""
import argparse,json,re,string
from pathlib import Path
from rapidfuzz.distance import Levenshtein

def norm(s): return re.sub(r'\s+',' ',s.lower().translate(str.maketrans('','',string.punctuation+'“”‘’…–—'))).strip()
def raw_norm(s): return re.sub(r'\s+',' ',s).strip()
def metrics(ref,hyp,normalizer=norm):
 r=normalizer(ref); h=normalizer(hyp); rw=r.split(); hw=h.split()
 return {'word_edits':Levenshtein.distance(rw,hw),'reference_words':max(1,len(rw)),'char_edits':Levenshtein.distance(r,h),'reference_chars':max(1,len(r))}
def main():
 p=argparse.ArgumentParser(); p.add_argument('baseline',type=Path);p.add_argument('candidate',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 b=json.loads(a.baseline.read_text());c=json.loads(a.candidate.read_text())
 if [x['filename'] for x in b['items']] != [x['filename'] for x in c['items']]: raise ValueError('items are misaligned')
 groups={'all':[],'reference_contains_digit':[],'reference_has_no_digit':[]}; rows=[]; by_speaker={}
 for x,y in zip(b['items'],c['items']):
  if x['speaker_id']!=y['speaker_id']: raise ValueError('speaker mismatch')
  d={'filename':x['filename'],'speaker_id':x['speaker_id'],'reference':x['reference'],'baseline':x['hypothesis'],'candidate':y['hypothesis'],'changed':x['hypothesis']!=y['hypothesis'],
     'baseline_normalized':metrics(x['reference'],x['hypothesis']),'candidate_normalized':metrics(y['reference'],y['hypothesis']),
     'baseline_raw':metrics(x['reference'],x['hypothesis'],raw_norm),'candidate_raw':metrics(y['reference'],y['hypothesis'],raw_norm)}
  d['digit_bearing']=bool(re.search(r'\d',x['reference']));rows.append(d);groups['all'].append(d);groups['reference_contains_digit' if d['digit_bearing'] else 'reference_has_no_digit'].append(d);by_speaker.setdefault(str(x['speaker_id']),[]).append(d)
 def summarize(rs,key):
  if not rs: return {'utterances':0,'changed_hypotheses':0,'baseline_WER_or_raw_WER':None,'candidate_WER_or_raw_WER':None,'delta_WER':None,'baseline_CER_or_raw_CER':None,'candidate_CER_or_raw_CER':None,'delta_CER':None}
  bw=sum(x['baseline_'+key]['word_edits'] for x in rs); cw=sum(x['candidate_'+key]['word_edits'] for x in rs); br=sum(x['baseline_'+key]['reference_words'] for x in rs)
  bc=sum(x['baseline_'+key]['char_edits'] for x in rs); cc=sum(x['candidate_'+key]['char_edits'] for x in rs); cr=sum(x['baseline_'+key]['reference_chars'] for x in rs)
  return {'utterances':len(rs),'changed_hypotheses':sum(x['changed'] for x in rs),'baseline_WER_or_raw_WER':bw/br,'candidate_WER_or_raw_WER':cw/br,'delta_WER':(cw-bw)/br,'baseline_CER_or_raw_CER':bc/cr,'candidate_CER_or_raw_CER':cc/cr,'delta_CER':(cc-bc)/cr}
 out={'baseline':str(a.baseline),'candidate':str(a.candidate),'groups':{k:{'normalized':summarize(v,'normalized'),'raw':summarize(v,'raw')} for k,v in groups.items()},'speaker_groups':{k:summarize(v,'normalized') for k,v in sorted(by_speaker.items())},'changed_items':[x for x in rows if x['changed']]}
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');print(json.dumps({'groups':out['groups'],'changed':len(out['changed_items'])},indent=2))
if __name__=='__main__':main()
