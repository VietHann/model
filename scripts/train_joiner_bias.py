#!/usr/bin/env python3
"""Train only the RNN-T joiner output bias on a small local manifest.

The immutable base checkpoint is loaded strictly (except its documented unused
auxiliary CTC output tensors). The artifact is a reversible additive bias patch.
"""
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
    p.add_argument("--manifest", type=Path, default=Path("datasets/manifests/fleurs-vi-train.jsonl"))
    p.add_argument("--model-dir", type=Path, default=Path("gipformer1.5-68M-rnnt"))
    p.add_argument("--icefall-dir", type=Path, default=Path("runtime/icefall"))
    p.add_argument("--steps", type=int, default=59)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--l2", type=float, default=1e-3)
    p.add_argument("--scope", choices=["bias", "projection"], default="bias",
                    help="Train only the output bias or the full joiner output linear layer")
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this experiment")
    entries = [json.loads(x) for x in a.manifest.read_text().splitlines() if x.strip()]
    if not entries:
        raise ValueError("empty training manifest")
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)

    # Reuse the official inference loader and Icefall's exact model construction.
    sys.path.insert(0, str(Path("upstream/gipformer").resolve()))
    import infer_pytorch
    infer_pytorch.setup_icefall(a.icefall_dir.resolve())
    from train import add_model_arguments, get_model, get_params
    parser = argparse.ArgumentParser()
    add_model_arguments(parser)
    model_args = parser.parse_args([])
    old_git_dir = os.environ.get("GIT_DIR")
    os.environ["GIT_DIR"] = str(a.icefall_dir.resolve() / ".git")
    params = get_params()
    if old_git_dir is None:
        os.environ.pop("GIT_DIR", None)
    else:
        os.environ["GIT_DIR"] = old_git_dir
    params.update(vars(model_args))
    params.context_size = 2
    token_table = k2.SymbolTable.from_file(str((a.model_dir / "tokens.txt").resolve()))
    params.blank_id = token_table["<blk>"]
    params.unk_id = token_table["<unk>"]
    params.vocab_size = sum(not s.startswith("#") for s in token_table.symbols)
    if params.blank_id == 0:
        params.vocab_size -= 1
    params.vocab_size += 1
    sp = spm.SentencePieceProcessor()
    if not sp.load(str((a.model_dir / "bpe.model").resolve())):
        raise RuntimeError("could not load SentencePiece model")
    params.blank_id = sp.piece_to_id("<blk>")
    params.sos_id = params.eos_id = sp.piece_to_id("<sos/eos>")
    params.vocab_size = sp.get_piece_size()

    model = get_model(params)
    ckpt_path = a.model_dir / "model.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    unused = {"ctc_output.1.weight", "ctc_output.1.bias"}
    removed = {k: state.pop(k) for k in list(state) if k in unused}
    if set(removed) != unused:
        raise RuntimeError(f"expected known auxiliary CTC keys, got {sorted(removed)}")
    model.load_state_dict(state, strict=True)
    device = torch.device("cuda:0")
    model.to(device).eval()
    for param in model.parameters():
        param.requires_grad_(False)
    output_layer = model.joiner.output_linear
    if a.scope == "bias":
        trainable = {"bias": output_layer.bias}
    else:
        trainable = {"weight": output_layer.weight, "bias": output_layer.bias}
    initial = {name: value.detach().clone() for name, value in trainable.items()}
    for value in trainable.values():
        value.requires_grad_(True)
    optimizer = torch.optim.Adam(list(trainable.values()), lr=a.lr)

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
    start = time.perf_counter()
    losses = []
    for step in range(a.steps):
        entry = entries[order[step % len(order)]]
        wave, sr = torchaudio.load(str(Path(entry["audio"]).resolve()))
        if sr != 16000:
            wave = torchaudio.functional.resample(wave, sr, 16000)
        wave = wave[0].contiguous().to(device)
        features = fbank([wave])[0]
        features = features.unsqueeze(0)
        x_lens = torch.tensor([features.size(1)], device=device)
        labels = sp.encode(entry["reference"], out_type=int)
        y = k2.RaggedTensor([labels])
        optimizer.zero_grad(set_to_none=True)
        simple_loss, pruned_loss, *_ = model(
            x=features,
            x_lens=x_lens,
            y=y,
            prune_range=5,
            am_scale=0.0,
            lm_scale=0.0,
        )
        loss = (simple_loss + 0.1 * pruned_loss) / max(1, len(labels))
        if a.l2:
            loss = loss + a.l2 * sum(torch.mean((value - initial[name]) ** 2) for name, value in trainable.items())
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        loss.backward()
        if any(value.grad is None or not torch.isfinite(value.grad).all() for value in trainable.values()):
            raise RuntimeError(f"missing or non-finite gradient at step {step}")
        optimizer.step()
        losses.append({"step": step + 1, "loss": float(loss.detach().cpu()), "simple_loss": float(simple_loss.detach().cpu()), "pruned_loss": float(pruned_loss.detach().cpu())})
        if (step + 1) % 10 == 0 or step + 1 == a.steps:
            print(f"step={step + 1}/{a.steps} loss={losses[-1]['loss']:.5f}", flush=True)

    patch = {name: (value.detach() - initial[name]).cpu() for name, value in trainable.items()}
    if a.scope == "bias":
        patch = patch["bias"]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(patch, a.output)
    patch_values = {"bias": patch} if torch.is_tensor(patch) else patch
    patch_l2 = torch.sqrt(sum(torch.sum(value.float() ** 2) for value in patch_values.values()))
    metadata = {
        "method": f"joiner.output_linear.{a.scope}; Adam on token-normalized (simple RNNT + 0.1 * pruned RNNT) loss",
        "manifest": str(a.manifest),
        "manifest_sha256": sha256(a.manifest),
        "parent_checkpoint": str(ckpt_path),
        "parent_checkpoint_sha256": sha256(ckpt_path),
        "steps": a.steps,
        "lr": a.lr,
        "l2": a.l2,
        "seed": a.seed,
        "training_examples": len(entries),
        "trainable_parameters": sum(value.numel() for value in trainable.values()),
        "patch_l2": float(patch_l2),
        "patch_max_abs": max(float(value.float().abs().max()) for value in patch_values.values()),
        "elapsed_seconds": time.perf_counter() - start,
        "device": torch.cuda.get_device_name(device),
        "losses": losses,
        "patch_file": str(a.output),
    }
    a.output.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in metadata.items() if k != "losses"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
