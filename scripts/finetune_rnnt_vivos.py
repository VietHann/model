#!/usr/bin/env python3
"""Speaker-disjoint, one-epoch Gipformer RNN-T fine-tuning on VIVOS train data."""
import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import k2
import kaldifeat
import sentencepiece as spm
import torch
import torchaudio


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, default=Path("datasets/manifests/vivos-train-speakers-01-12.jsonl"))
    p.add_argument("--model-dir", type=Path, default=Path("gipformer1.5-68M-rnnt"))
    p.add_argument("--icefall-dir", type=Path, default=Path("runtime/icefall"))
    p.add_argument("--scope", choices=["full", "last_encoder_stack_joiner"], required=True)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=20261130)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    entries = [json.loads(line) for line in a.manifest.read_text().splitlines() if line.strip()]
    if not entries:
        raise ValueError("training manifest is empty")
    speakers = {x["speaker_id"] for x in entries}
    if any(x.get("source_split") != "train" for x in entries):
        raise ValueError("only source train examples can be used for optimization")
    if len(speakers) < 2:
        raise ValueError("training set must include multiple speakers")
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)

    sys.path.insert(0, str(Path("upstream/gipformer").resolve()))
    import infer_pytorch
    infer_pytorch.setup_icefall(a.icefall_dir.resolve())
    from train import add_model_arguments, get_model, get_params
    model_args = argparse.ArgumentParser()
    add_model_arguments(model_args)
    params = get_params()
    old_git_dir = os.environ.get("GIT_DIR")
    os.environ["GIT_DIR"] = str(a.icefall_dir.resolve() / ".git")
    params.update(vars(model_args.parse_args([])))
    if old_git_dir is None:
        os.environ.pop("GIT_DIR", None)
    else:
        os.environ["GIT_DIR"] = old_git_dir
    params.context_size = 2
    sp = spm.SentencePieceProcessor()
    if not sp.load(str((a.model_dir / "bpe.model").resolve())):
        raise RuntimeError("could not load SentencePiece tokenizer")
    params.blank_id = sp.piece_to_id("<blk>")
    params.sos_id = params.eos_id = sp.piece_to_id("<sos/eos>")
    params.vocab_size = sp.get_piece_size()
    model = get_model(params)

    parent_path = a.model_dir / "model.pt"
    parent = torch.load(parent_path, map_location="cpu", weights_only=False)
    state = parent["model"] if isinstance(parent, dict) and "model" in parent else parent
    state = dict(state)
    unused = {"ctc_output.1.weight", "ctc_output.1.bias"}
    removed = {k: state.pop(k) for k in list(state) if k in unused}
    if set(removed) != unused:
        raise RuntimeError(f"unexpected auxiliary CTC keys: {sorted(removed)}")
    model.load_state_dict(state, strict=True)
    auxiliary_ctc = removed
    device = torch.device("cuda:0")
    model.to(device)

    for name, param in model.named_parameters():
        selected = (a.scope == "full")
        if a.scope == "last_encoder_stack_joiner":
            last_stack = len(model.encoder.encoders) - 1
            selected = name.startswith(f"encoder.encoders.{last_stack}.") or name.startswith("joiner.")
        param.requires_grad_(selected)
    trainable = [(n, p_) for n, p_ in model.named_parameters() if p_.requires_grad]
    trainable_count = sum(p_.numel() for _, p_ in trainable)
    if not trainable:
        raise RuntimeError("no parameters selected for training")
    optimizer = torch.optim.AdamW([p_ for _, p_ in trainable], lr=a.lr, weight_decay=a.weight_decay)

    opts = kaldifeat.FbankOptions()
    opts.device = device
    opts.frame_opts.dither = 0
    opts.frame_opts.snip_edges = False
    opts.frame_opts.samp_freq = 16000
    opts.mel_opts.num_bins = 80
    opts.mel_opts.high_freq = -400
    fbank = kaldifeat.Fbank(opts)
    order_gen = torch.Generator().manual_seed(a.seed)
    order = torch.randperm(len(entries), generator=order_gen).tolist()
    model.train()
    start = time.perf_counter()
    losses = []
    missing_gradient_counts = {}
    for step, idx in enumerate(order, start=1):
        entry = entries[idx]
        wave, sr = torchaudio.load(str(Path(entry["audio"]).resolve()))
        if sr != 16000:
            wave = torchaudio.functional.resample(wave, sr, 16000)
        wave = wave[0].contiguous().to(device)
        features = fbank([wave])[0].unsqueeze(0)
        x_lens = torch.tensor([features.size(1)], device=device)
        labels = sp.encode(entry["reference"], out_type=int)
        if not labels:
            raise ValueError(f"empty token sequence at {entry['filename']}")
        y = k2.RaggedTensor([labels])
        optimizer.zero_grad(set_to_none=True)
        simple_loss, pruned_loss, *_ = model(
            x=features, x_lens=x_lens, y=y, prune_range=5, am_scale=0.0, lm_scale=0.0
        )
        loss = (simple_loss + 0.1 * pruned_loss) / len(labels)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        loss.backward()
        nonfinite = [n for n, p_ in trainable if p_.grad is not None and not torch.isfinite(p_.grad).all()]
        if nonfinite:
            raise RuntimeError(f"non-finite gradients at step {step}: {nonfinite[:8]}")
        for n, p_ in trainable:
            if p_.grad is None:
                missing_gradient_counts[n] = missing_gradient_counts.get(n, 0) + 1
        grad_norm = torch.nn.utils.clip_grad_norm_([p_ for _, p_ in trainable], max_norm=5.0)
        optimizer.step()
        losses.append({"step": step, "loss": float(loss.detach()), "simple_loss": float(simple_loss.detach()),
                       "pruned_loss": float(pruned_loss.detach()), "grad_norm_preclip": float(grad_norm)})
        if step % 100 == 0 or step == len(order):
            recent = sum(r["loss"] for r in losses[-100:]) / min(100, len(losses))
            print(f"step={step}/{len(order)} mean_loss_last100={recent:.4f}", flush=True)

    a.output_dir.mkdir(parents=True, exist_ok=False)
    candidate_state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    # Keep the publisher's two unused CTC tensors in the full checkpoint. The
    # inference loader verifies and removes exactly these known auxiliary keys.
    candidate_state.update({k: v.detach().cpu().contiguous() for k, v in auxiliary_ctc.items()})
    torch.save({"model": candidate_state}, a.output_dir / "model.pt")
    for name in ("config.json", "bpe.model", "tokens.txt"):
        (a.output_dir / name).write_bytes((a.model_dir / name).read_bytes())
    metadata = {
        "scope": a.scope, "trainable_parameters": trainable_count, "training_examples": len(entries),
        "training_speakers": sorted(speakers), "manifest": str(a.manifest),
        "manifest_sha256": sha256(a.manifest), "seed": a.seed, "epochs": 1,
        "optimizer": "AdamW", "learning_rate": a.lr, "weight_decay": a.weight_decay,
        "loss": "token-normalized simple RNN-T + 0.1 * pruned RNN-T; prune_range=5",
        "gradient_clip_norm": 5.0, "parent_checkpoint_sha256": sha256(parent_path),
        "candidate_checkpoint_sha256": sha256(a.output_dir / "model.pt"),
        "parameters_without_gradient_steps": missing_gradient_counts,
        "elapsed_seconds": time.perf_counter() - start,
        "device": torch.cuda.get_device_name(device), "losses": losses,
    }
    (a.output_dir / "training.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in metadata.items() if k != "losses"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
