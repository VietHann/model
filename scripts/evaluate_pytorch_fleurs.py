#!/usr/bin/env python3
"""Run the official PyTorch inference path on FLEURS vi_vn dev."""
import argparse, csv, hashlib, json, math, re, string, subprocess, sys, time
from pathlib import Path

from jiwer import cer, process_words

def normalize(s):
    return re.sub(r"\s+", " ", s.lower().translate(str.maketrans("", "", string.punctuation + "“”‘’…–—"))).strip()

def sha256_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--split-dir',type=Path,default=Path('datasets/fleurs_vi/dev'))
    p.add_argument('--manifest',type=Path,default=None)
    p.add_argument('--model-dir',type=Path,default=Path('gipformer1.5-68M-rnnt'))
    p.add_argument('--joiner-bias-patch',type=Path,default=None)
    p.add_argument('--decoding-method',choices=['greedy_search','modified_beam_search','fast_beam_search'],default='greedy_search')
    p.add_argument('--beam-size',type=int,default=4)
    p.add_argument('--ilme-scale',type=float,default=0.0)
    p.add_argument('--fast-beam',type=float,default=20.0)
    p.add_argument('--max-contexts',type=int,default=8)
    p.add_argument('--max-states',type=int,default=64)
    p.add_argument('--trace-json',type=Path,default=None,
                   help='Optional compact greedy activation/logit trace path; requires a manifest')
    p.add_argument('--trace-counterfactual-bias-patch',type=Path,default=None,
                   help='Optional additive bias patch used read-only against baseline logits')
    p.add_argument('--output',type=Path,default=None)
    p.add_argument('--limit',type=int,default=0)
    a=p.parse_args()
    if a.ilme_scale != 0 and a.decoding_method != 'fast_beam_search':
        p.error('--ilme-scale requires --decoding-method fast_beam_search')
    if not math.isfinite(a.ilme_scale):
        p.error('--ilme-scale must be finite')
    if not math.isfinite(a.fast_beam):
        p.error('--fast-beam must be finite')
    if a.decoding_method == 'fast_beam_search' and min(a.fast_beam,a.max_contexts,a.max_states) <= 0:
        p.error('fast_beam_search requires positive --fast-beam, --max-contexts, and --max-states')
    entries=[]
    if a.manifest:
        entries=[json.loads(line) for line in a.manifest.read_text().splitlines() if line.strip()]
        entries=[{**e,'filename':e.get('filename',Path(e['audio']).name)} for e in entries]
    else:
        with (a.split_dir/'dev.tsv').open(encoding='utf-8') as f:
            for r in csv.reader(f,delimiter='\t'):
                if len(r)>=7: entries.append({'speaker_id':r[0],'filename':r[1],'reference':r[2],'gender':r[6]})
    if a.limit: entries=entries[:a.limit]
    source=(Path(__file__).resolve().parents[1]/'vendor/gipformer/infer_pytorch.py').resolve()
    model_checkpoint=(a.model_dir/'model.pt').resolve()
    checkpoint_sha256=sha256_file(model_checkpoint)
    audio_root=(a.split_dir/'audio'/'dev').resolve()
    audio_paths=[str(Path(e['audio']).resolve()) if a.manifest else str(audio_root/e['filename']) for e in entries]
    argv=[sys.executable,str(source),'--model-dir',str(a.model_dir.resolve()),'--device','cuda','--decoding-method',a.decoding_method,'--beam-size',str(a.beam_size),'--icefall-dir',str(Path('runtime/icefall').resolve())]
    if a.decoding_method == 'fast_beam_search':
        argv += ['--fast-beam',str(a.fast_beam),'--max-contexts',str(a.max_contexts),'--max-states',str(a.max_states),'--ilme-scale',str(a.ilme_scale)]
    if a.joiner_bias_patch: argv += ['--joiner-bias-patch',str(a.joiner_bias_patch.resolve())]
    if a.trace_json:
        if not a.manifest: raise ValueError('--trace-json requires --manifest')
        argv += ['--trace-json',str(a.trace_json.resolve())]
        if a.trace_counterfactual_bias_patch:
            argv += ['--trace-counterfactual-bias-patch',str(a.trace_counterfactual_bias_patch.resolve())]
    argv += ['--audio']+audio_paths
    started=time.perf_counter(); proc=subprocess.Popen(argv,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
    by_file={path:e for path,e in zip(audio_paths,entries)}; outputs=[]; log=[]
    for line in proc.stdout:
        log.append(line)
        if line.startswith('RESULT_JSON:'):
            r=json.loads(line[len('RESULT_JSON:'):]); e=by_file[r['file']]
            outputs.append({**e,'hypothesis':r['text'],'elapsed_seconds':r['elapsed_seconds'],'audio_seconds':r['audio_seconds'],'rtf':r['rtf']})
            if len(outputs)%50==0 or len(outputs)==len(entries): print(f"decoded {len(outputs)}/{len(entries)}",flush=True)
    code=proc.wait(); Path('reports/pytorch-inference.log').write_text(''.join(log))
    if code: raise RuntimeError(f"upstream inference exited {code}; see reports/pytorch-inference.log")
    if len(outputs)!=len(entries): raise RuntimeError(f"expected {len(entries)} outputs, got {len(outputs)}")
    refs=[normalize(x['reference']) for x in outputs]; hyps=[normalize(x['hypothesis']) for x in outputs]
    words=process_words(refs,hyps); raw=process_words([x['reference'] for x in outputs],[x['hypothesis'] for x in outputs])
    audio=sum(x['audio_seconds'] for x in outputs); infer=sum(x['elapsed_seconds'] for x in outputs)
    if a.manifest:
        manifest_dataset=entries[0].get('dataset','unspecified dataset') if entries else 'unspecified dataset'
        manifest_split=entries[0].get('evaluation_role') or (entries[0].get('source_split','train')+' subset') if entries else 'manifest subset'
        manifest_license=entries[0].get('license','unspecified') if entries else 'unspecified'
        dataset_label=manifest_dataset+' '+manifest_split
        split_label=manifest_split
    else:
        manifest_license='CC-BY-4.0'; dataset_label='google/fleurs vi_vn dev'; split_label='dev only; official test untouched'
    default_output=(Path('reports/fleurs-dev-pytorch-greedy-cuda.json') if a.decoding_method=='greedy_search' else Path('reports/fleurs-dev-pytorch-'+a.decoding_method+('-ilme-'+str(a.ilme_scale) if a.decoding_method=='fast_beam_search' else '')+'.json'))
    output_path=a.output or default_output
    result={'dataset':dataset_label,'license':manifest_license,'split':split_label,'manifest':str(a.manifest) if a.manifest else None,'model_precision':'pytorch_fp32','model_checkpoint':str(model_checkpoint),'model_checkpoint_sha256':checkpoint_sha256,'weight_patch':str(a.joiner_bias_patch) if a.joiner_bias_patch else None,'device':'cuda (Tesla T4)','decoder':a.decoding_method,'beam_size':a.beam_size if a.decoding_method=='modified_beam_search' else None,'fast_beam':a.fast_beam if a.decoding_method=='fast_beam_search' else None,'max_contexts':a.max_contexts if a.decoding_method=='fast_beam_search' else None,'max_states':a.max_states if a.decoding_method=='fast_beam_search' else None,'ilme_scale':a.ilme_scale if a.decoding_method=='fast_beam_search' else None,'normalization':'lowercase, punctuation stripped, whitespace collapsed; digits preserved','word_unit_note':'Vietnamese whitespace-token WER approximates syllable error rate; CER also reported','examples':len(outputs),'WER':words.wer,'CER':cer(refs,hyps),'WER_raw':raw.wer,'CER_raw':cer([x['reference'] for x in outputs],[x['hypothesis'] for x in outputs]),'substitutions':words.substitutions,'deletions':words.deletions,'insertions':words.insertions,'audio_seconds':audio,'inference_seconds_end_to_end':infer,'RTF':infer/audio,'wall_seconds_including_model_setup':time.perf_counter()-started,'items':outputs}
    output_path.parent.mkdir(parents=True,exist_ok=True); output_path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='items'},ensure_ascii=False,indent=2)); print(f"Saved {output_path}")
if __name__=='__main__': main()
