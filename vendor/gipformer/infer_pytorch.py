#!/usr/bin/env python3
"""
Gipformer PyTorch Inference - Vietnamese ASR
Uses icefall/k2 for native PyTorch speech recognition.

Usage:
    python infer_pytorch.py --audio data/audio1.wav
    python infer_pytorch.py --audio data/audio1.wav --device cuda
    python infer_pytorch.py --audio data/audio1.wav --version 1
    python infer_pytorch.py --audio data/audio1.wav --model-dir ./huggingface/gipformer1.5-68M-rnnt
    python infer_pytorch.py --audio file1.wav file2.wav
    python infer_pytorch.py --audio data/audio1.wav --decoding-method modified_beam_search
"""

import argparse
import importlib.abc
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
import types
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

try:
    from huggingface_hub import hf_hub_download
except ImportError:
    print("Error: huggingface_hub is not installed.")
    print("Install it with: pip install huggingface_hub")
    sys.exit(1)

# HuggingFace repo per model version. Both repos use the same canonical
# filenames (model.pt, bpe.model, tokens.txt).
REPO_IDS = {
    "1": "g-group-ai-lab/gipformer-68M-rnnt",
    "1.5": "g-group-ai-lab/gipformer1.5-68M-rnnt",
}
DEFAULT_VERSION = "1.5"

ICEFALL_REPO = "https://github.com/k2-fsa/icefall.git"
SAMPLE_RATE = 16000
DEFAULT_ICEFALL_DIR = Path.home() / ".cache" / "gipformer" / "icefall"

PT_FILES = {
    "checkpoint": "model.pt",
    "bpe_model": "bpe.model",
    "tokens": "tokens.txt",
}


# ── Lhotse mock (only used for training, not inference) ──────────────────────


class _MockModule(types.ModuleType):
    """Returns a dummy class for any attribute access."""

    class _Dummy:
        def __init__(self, *a, **kw):
            pass

        def __call__(self, *a, **kw):
            return self

        def __getattr__(self, name):
            return type(self)()

    def __getattr__(self, name):
        return self._Dummy


class _LhotseFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Import hook that provides mock lhotse modules.

    lhotse is a training-only dependency; inference never touches it. Rather
    than require the heavy package, we satisfy icefall's `import lhotse...`
    with dummy modules.

    Uses the find_spec / exec_module protocol — the legacy find_module /
    load_module API was removed in Python 3.12.
    """

    def find_spec(self, fullname, path=None, target=None):
        if fullname == "lhotse" or fullname.startswith("lhotse."):
            return importlib.util.spec_from_loader(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        mod = _MockModule(spec.name)
        mod.__path__ = []
        mod.__file__ = "<mocked>"
        mod.__version__ = "0.0.0"
        return mod

    def exec_module(self, module):
        pass


# ── Setup ────────────────────────────────────────────────────────────────────


def setup_icefall(icefall_dir: Path) -> None:
    """Clone icefall (sparse + shallow) if needed and configure sys.path."""
    marker = icefall_dir / "icefall" / "__init__.py"
    if not marker.exists():
        print("Setting up icefall (one-time download)...")
        icefall_dir.parent.mkdir(parents=True, exist_ok=True)
        if icefall_dir.exists():
            import shutil

            shutil.rmtree(icefall_dir)

        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--filter=blob:none",
                "--sparse",
                ICEFALL_REPO,
                str(icefall_dir),
            ],
            check=True,
        )
        subprocess.run(
            ["git", "sparse-checkout", "set", "icefall", "egs/librispeech/ASR"],
            cwd=str(icefall_dir),
            check=True,
        )
        print("Icefall setup complete.")

    # Mock lhotse before any icefall imports
    sys.meta_path.insert(0, _LhotseFinder())

    # Add icefall to sys.path
    for p in [
        str(icefall_dir),
        str(icefall_dir / "egs" / "librispeech" / "ASR"),
        str(icefall_dir / "egs" / "librispeech" / "ASR" / "zipformer"),
    ]:
        if p not in sys.path:
            sys.path.insert(0, p)


def load_model_files(version: str = DEFAULT_VERSION, model_dir: str = None) -> dict:
    """Resolve the PyTorch model files, downloading them from HuggingFace if needed.

    Args:
        version: Model version key, see REPO_IDS.
        model_dir: Local directory holding the model files. When given, nothing
            is downloaded and the files are read straight from disk.

    Returns:
        Dict with local paths to the checkpoint, bpe model, and tokens files.
    """
    if model_dir:
        directory = Path(model_dir).expanduser()
        if not directory.is_dir():
            print(f"Error: model directory not found: {directory}")
            sys.exit(1)

        print(f"Loading model from {directory}...")
        paths = {}
        for key, filename in PT_FILES.items():
            path = directory / filename
            if not path.exists():
                print(f"Error: missing '{filename}' in {directory}")
                sys.exit(1)
            paths[key] = str(path)
        return paths

    repo_id = REPO_IDS[version]
    print(f"Downloading model from {repo_id}...")
    try:
        paths = {
            key: hf_hub_download(repo_id=repo_id, filename=filename)
            for key, filename in PT_FILES.items()
        }
    except Exception as e:
        print(f"Error: could not fetch the model from {repo_id} ({e}).")
        print("Pass --model-dir to load the model from a local directory instead.")
        sys.exit(1)
    print("Model downloaded successfully.")
    return paths


# The k2 stream/lattice routine below is adapted from Icefall's
# pruned_transducer_stateless2/beam_search.py (Copyright 2021 Xiaomi Corp.);
# see ICEFALL-LICENSE-APACHE-2.0.txt. The ILM score correction follows the
# nonblank-only formulation in Zhou et al. (2021), rather than Icefall's
# full-vocabulary subtraction.
def fast_beam_search_one_best_nonblank_ilme(
    model,
    decoding_graph,
    encoder_out,
    encoder_out_lens,
    beam,
    max_states,
    max_contexts,
    k2,
    torch,
    one_best_decoding,
    get_texts,
    temperature=1.0,
    ilme_scale=0.0,
    blank_penalty=0.0,
):
    """Fast RNN-T beam search with ILM correction on labels only.

    The RNN-T posterior is over labels plus blank, while the ILM is normalized
    over nonblank labels. The correction therefore leaves blank scores intact.
    The lattice/stream operations follow Icefall's fast beam search API.
    """
    if model.decoder.blank_id != 0:
        raise ValueError(
            f"k2 RNN-T fast search expects blank ID 0; got {model.decoder.blank_id}"
        )
    if not math.isfinite(ilme_scale) or ilme_scale < 0:
        raise ValueError("ILME scale must be finite and non-negative")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if not math.isfinite(blank_penalty):
        raise ValueError("blank penalty must be finite")

    context_size = model.decoder.context_size
    vocab_size = model.decoder.vocab_size
    batch_size, num_frames, _ = encoder_out.shape
    config = k2.RnntDecodingConfig(
        vocab_size=vocab_size,
        decoder_history_len=context_size,
        beam=beam,
        max_contexts=max_contexts,
        max_states=max_states,
    )
    streams = k2.RnntDecodingStreams(
        [k2.RnntDecodingStream(decoding_graph) for _ in range(batch_size)], config
    )
    projected_encoder = model.joiner.encoder_proj(encoder_out)
    nonblank = torch.arange(vocab_size, device=encoder_out.device) != 0

    for frame in range(num_frames):
        shape, contexts = streams.get_contexts()
        contexts = contexts.to(torch.int64)
        decoder_out = model.decoder(contexts, need_pad=False)
        decoder_out = model.joiner.decoder_proj(decoder_out)
        current_encoder = torch.index_select(
            projected_encoder[:, frame:frame + 1, :],
            0,
            shape.row_ids(1).to(torch.int64),
        )
        logits = model.joiner(
            current_encoder.unsqueeze(2), decoder_out.unsqueeze(1), project_input=False
        ).squeeze(1).squeeze(1)
        if blank_penalty != 0:
            logits[:, 0] -= blank_penalty
        log_probs = (logits / temperature).log_softmax(dim=-1)

        if ilme_scale != 0:
            ilme_logits = model.joiner(
                torch.zeros_like(current_encoder).unsqueeze(2),
                decoder_out.unsqueeze(1),
                project_input=False,
            ).squeeze(1).squeeze(1)
            ilme_label_log_probs = (
                ilme_logits[:, nonblank] / temperature
            ).log_softmax(dim=-1)
            log_probs[:, nonblank] -= ilme_scale * ilme_label_log_probs

        streams.advance(log_probs)

    streams.terminate_and_flush_to_streams()
    lattice = streams.format_output(encoder_out_lens.tolist())
    best_path = one_best_decoding(lattice)
    return get_texts(best_path)


# ── Main ─────────────────────────────────────────────────────────────────────


def main():
    # Pre-parse to get icefall directory before importing icefall modules
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument(
        "--icefall-dir", type=str, default=str(DEFAULT_ICEFALL_DIR)
    )
    pre_args, _ = pre_parser.parse_known_args()

    setup_icefall(Path(pre_args.icefall_dir))

    # Deferred imports (require icefall in sys.path)
    import k2
    import kaldifeat
    import sentencepiece as spm
    import torch
    import torchaudio
    from pruned_transducer_stateless2.beam_search import (
        greedy_search_batch,
        modified_beam_search,
    )
    from icefall.decode import one_best_decoding
    from icefall.utils import get_texts
    from torch.nn.utils.rnn import pad_sequence
    from train import add_model_arguments, get_model, get_params

    # Full argument parser
    parser = argparse.ArgumentParser(
        description="Gipformer PyTorch Inference - Vietnamese ASR",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Examples:\n"
        "  python infer_pytorch.py --audio data/audio1.wav\n"
        "  python infer_pytorch.py --audio data/audio1.wav --device cuda\n"
        "  python infer_pytorch.py --audio data/audio1.wav --version 1\n"
        "  python infer_pytorch.py --audio data/audio1.wav --decoding-method fast_beam_search --ilme-scale 0.2\n"
        "  python infer_pytorch.py --audio data/audio1.wav --model-dir ./local/model\n"
        "  python infer_pytorch.py --audio f1.wav f2.wav\n",
    )
    parser.add_argument(
        "--audio",
        type=str,
        nargs="+",
        required=True,
        help="Path(s) to audio file(s) to transcribe",
    )
    parser.add_argument(
        "--version",
        type=str,
        choices=sorted(REPO_IDS),
        default=DEFAULT_VERSION,
        help=f"Gipformer model version (default: {DEFAULT_VERSION})",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=None,
        help="Load the model from a local directory instead of HuggingFace",
    )
    parser.add_argument("--joiner-bias-patch", type=str, default=None,
                        help="Optional saved additive vector for joiner.output_linear.bias")
    parser.add_argument("--trace-json", type=str, default=None,
                        help="Optional path for compact encoder and per-frame joiner-logit traces (greedy only)")
    parser.add_argument("--trace-encoder-layers-json", type=str, default=None,
                        help="Optional per-item RMS summaries for every Zipformer encoder layer")
    parser.add_argument("--trace-counterfactual-bias-patch", type=str, default=None,
                        help="Compute counterfactual argmaxes by adding this vector to traced baseline logits; weights are not changed")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device: cpu, cuda, cuda:N, or auto (default: auto)",
    )
    parser.add_argument(
        "--decoding-method",
        type=str,
        choices=["greedy_search", "modified_beam_search", "fast_beam_search"],
        default="modified_beam_search",
        help="Decoding method (default: modified_beam_search)",
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=4,
        help="Beam size for modified_beam_search (default: 4)",
    )
    parser.add_argument(
        "--ilme-scale",
        type=float,
        default=0.0,
        help="Internal-LM subtraction scale for fast_beam_search only (default: 0; no correction)",
    )
    parser.add_argument(
        "--fast-beam",
        type=float,
        default=20.0,
        help="Search beam for fast_beam_search (default: 20)",
    )
    parser.add_argument(
        "--max-contexts",
        type=int,
        default=8,
        help="Maximum contexts per frame for fast_beam_search (default: 8)",
    )
    parser.add_argument(
        "--max-states",
        type=int,
        default=64,
        help="Maximum states per frame for fast_beam_search (default: 64)",
    )
    parser.add_argument(
        "--context-size",
        type=int,
        default=2,
        help="Decoder context size (default: 2)",
    )
    parser.add_argument(
        "--icefall-dir",
        type=str,
        default=str(DEFAULT_ICEFALL_DIR),
        help="Path to icefall clone (default: ~/.cache/gipformer/icefall)",
    )

    add_model_arguments(parser)
    args = parser.parse_args()

    if args.ilme_scale != 0 and args.decoding_method != "fast_beam_search":
        parser.error("--ilme-scale requires --decoding-method fast_beam_search")
    if not math.isfinite(args.ilme_scale):
        parser.error("--ilme-scale must be finite")
    if not math.isfinite(args.fast_beam):
        parser.error("--fast-beam must be finite")
    if args.decoding_method == "fast_beam_search" and min(args.fast_beam, args.max_contexts, args.max_states) <= 0:
        parser.error("fast_beam_search requires positive --fast-beam, --max-contexts, and --max-states")

    # Build params (temporarily point GIT_DIR to icefall to avoid git warnings)
    old_git_dir = os.environ.get("GIT_DIR")
    os.environ["GIT_DIR"] = str(Path(pre_args.icefall_dir) / ".git")
    params = get_params()
    if old_git_dir is None:
        os.environ.pop("GIT_DIR", None)
    else:
        os.environ["GIT_DIR"] = old_git_dir
    params.update(vars(args))

    # Resolve model files
    model_paths = load_model_files(args.version, args.model_dir)

    # Token table (for blank_id and vocab_size)
    token_table = k2.SymbolTable.from_file(model_paths["tokens"])
    params.blank_id = token_table["<blk>"]
    params.unk_id = token_table["<unk>"]

    # Count tokens excluding disambiguation symbols
    num_tokens = 0
    for s in token_table.symbols:
        if not s.startswith("#"):
            num_tokens += 1
    # Exclude token ID 0 (blank) from count
    if token_table["<blk>"] == 0:
        num_tokens -= 1
    params.vocab_size = num_tokens + 1

    # Device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")

    # Build and load model
    model = get_model(params)

    checkpoint = torch.load(
        model_paths["checkpoint"], map_location="cpu", weights_only=False
    )
    checkpoint_state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    unused_auxiliary_keys = {"ctc_output.1.weight", "ctc_output.1.bias"}
    present_auxiliary_keys = set(checkpoint_state) & unused_auxiliary_keys
    if present_auxiliary_keys not in (set(), unused_auxiliary_keys):
        raise RuntimeError(
            "Expected either both or neither unused auxiliary CTC tensors; "
            f"found {sorted(present_auxiliary_keys)}"
        )
    removed_auxiliary = {
        k: checkpoint_state.pop(k)
        for k in list(checkpoint_state)
        if k in unused_auxiliary_keys
    }
    incompat = model.load_state_dict(checkpoint_state, strict=True)
    print(
        "Strict state-dict load passed; unused auxiliary CTC tensors present: "
        f"{sorted(removed_auxiliary)}"
    )
    if args.joiner_bias_patch:
        patch = torch.load(args.joiner_bias_patch, map_location="cpu", weights_only=True)
        bias = model.joiner.output_linear.bias
        if not torch.is_tensor(patch) or patch.shape != bias.shape or not torch.isfinite(patch).all():
            raise ValueError(f"Invalid joiner bias patch: expected finite tensor of shape {tuple(bias.shape)}")
        with torch.no_grad():
            bias.add_(patch.to(dtype=bias.dtype, device=bias.device))
        print(f"Applied joiner bias patch: {args.joiner_bias_patch}; L2={patch.float().norm().item():.6g}, max_abs={patch.float().abs().max().item():.6g}")

    model.to(device)
    model.eval()

    trace_bias_patch = None
    trace_rows = []
    encoder_layer_trace_rows = []
    encoder_layer_trace_buffer = {}
    trace_buffers = {"joiner_frames": [], "activations": {}, "predictor_states": []}
    trace_hook_handles = []
    if args.trace_counterfactual_bias_patch and not args.trace_json:
        raise ValueError("--trace-counterfactual-bias-patch requires --trace-json")
    if args.trace_json and args.decoding_method != "greedy_search":
        raise ValueError("compact logit tracing currently supports greedy_search only")
    if args.trace_json and args.joiner_bias_patch:
        raise ValueError("trace the unedited baseline and use --trace-counterfactual-bias-patch for a read-only comparison")
    if args.trace_counterfactual_bias_patch:
        trace_bias_patch = torch.load(args.trace_counterfactual_bias_patch, map_location="cpu", weights_only=True)
        expected_shape = model.joiner.output_linear.bias.shape
        if not torch.is_tensor(trace_bias_patch) or trace_bias_patch.shape != expected_shape or not torch.isfinite(trace_bias_patch).all():
            raise ValueError(f"Invalid counterfactual bias patch: expected finite tensor of shape {tuple(expected_shape)}")
        trace_bias_patch = trace_bias_patch.float().to(device)

    if args.trace_json:
        def summarize_tensor(value):
            if isinstance(value, (tuple, list)):
                value = next((x for x in value if torch.is_tensor(x)), None)
            if not torch.is_tensor(value):
                return None
            value = value.detach().float()
            if value.ndim == 3 and value.size(0) == 1:
                frames = value[0]
                return {
                    "shape": list(value.shape),
                    "frame_l2": frames.norm(dim=-1).cpu().tolist(),
                    "frame_mean": frames.mean(dim=-1).cpu().tolist(),
                    "frame_std": frames.std(dim=-1, unbiased=False).cpu().tolist(),
                }
            return {"shape": list(value.shape), "mean": float(value.mean()), "std": float(value.std(unbiased=False)), "l2": float(value.norm())}

        def activation_hook(name):
            def hook(_module, _inputs, output):
                summary = summarize_tensor(output)
                if summary is not None:
                    trace_buffers["activations"][name] = summary
            return hook

        trace_hook_handles.append(model.encoder_embed.register_forward_hook(activation_hook("encoder_embed")))
        trace_hook_handles.append(model.encoder.register_forward_hook(activation_hook("encoder")))

        def predictor_hook(_module, inputs, output):
            # In greedy decoding the decoder input is the current RNN-T context;
            # pair its token IDs with a compact summary of the predictor output.
            context = inputs[0].detach().reshape(-1).cpu().tolist() if inputs and torch.is_tensor(inputs[0]) else []
            value = output.detach().float()
            trace_buffers["predictor_states"].append({
                "call_index": len(trace_buffers["predictor_states"]),
                "context_token_ids": [int(x) for x in context],
                "context_token_pieces": [sp.id_to_piece(int(x)) if int(x) >= 0 else "<s>" for x in context],
                "shape": list(value.shape),
                "mean": float(value.mean()),
                "std": float(value.std(unbiased=False)),
                "l2": float(value.norm()),
            })
        trace_hook_handles.append(model.decoder.register_forward_hook(predictor_hook))

        def joiner_logits_hook(_module, _inputs, output):
            logits = output.detach().float().reshape(-1, output.shape[-1])
            for row in logits:
                base_id = int(row.argmax())
                base_nonblank = row.clone()
                base_nonblank[model.decoder.blank_id] = -torch.inf
                base_nonblank_id = int(base_nonblank.argmax())
                record = {
                    "joiner_call_index": len(trace_buffers["joiner_frames"]),
                    "predictor_state_call_index": (trace_buffers["predictor_states"][-1]["call_index"] if trace_buffers["predictor_states"] else None),
                    "predictor_context_token_ids": (trace_buffers["predictor_states"][-1]["context_token_ids"] if trace_buffers["predictor_states"] else []),
                    "predictor_context_token_pieces": (trace_buffers["predictor_states"][-1]["context_token_pieces"] if trace_buffers["predictor_states"] else []),
                    "base_argmax_id": base_id,
                    "base_argmax_piece": sp.id_to_piece(base_id),
                    "base_effective_id": model.decoder.blank_id if base_id in (model.decoder.blank_id, params.unk_id) else base_id,
                    "blank_logit": float(row[model.decoder.blank_id]),
                    "best_nonblank_id": base_nonblank_id,
                    "best_nonblank_logit": float(base_nonblank[base_nonblank_id]),
                    "blank_to_best_nonblank_margin": float(row[model.decoder.blank_id] - base_nonblank[base_nonblank_id]),
                }
                if trace_bias_patch is not None:
                    counterfactual = row + trace_bias_patch
                    cf_id = int(counterfactual.argmax())
                    cf_nonblank = counterfactual.clone()
                    cf_nonblank[model.decoder.blank_id] = -torch.inf
                    cf_nonblank_id = int(cf_nonblank.argmax())
                    record.update({
                        "counterfactual_argmax_id": cf_id,
                        "counterfactual_argmax_piece": sp.id_to_piece(cf_id),
                        "counterfactual_effective_id": model.decoder.blank_id if cf_id in (model.decoder.blank_id, params.unk_id) else cf_id,
                        "counterfactual_blank_logit": float(counterfactual[model.decoder.blank_id]),
                        "counterfactual_best_nonblank_id": cf_nonblank_id,
                        "counterfactual_best_nonblank_logit": float(cf_nonblank[cf_nonblank_id]),
                        "counterfactual_blank_to_best_nonblank_margin": float(counterfactual[model.decoder.blank_id] - cf_nonblank[cf_nonblank_id]),
                    })
                trace_buffers["joiner_frames"].append(record)
        trace_hook_handles.append(model.joiner.output_linear.register_forward_hook(joiner_logits_hook))

    if args.trace_encoder_layers_json:
        def encoder_layer_hook(name):
            def hook(_module, _inputs, output):
                if not torch.is_tensor(output):
                    raise TypeError(f"Expected tensor from encoder layer {name}")
                value = output.detach().float()
                encoder_layer_trace_buffer.setdefault("layers", {})[name] = {
                    "shape": list(value.shape),
                    "rms": float(value.square().mean().sqrt()),
                    "mean": float(value.mean()),
                    "std": float(value.std(unbiased=False)),
                }
            return hook

        if not hasattr(model.encoder, "encoders"):
            raise RuntimeError("Expected Zipformer encoder stacks for layer tracing")
        for stack_index, stack in enumerate(model.encoder.encoders):
            core = getattr(stack, "encoder", stack)
            layers = getattr(core, "layers", None)
            if layers is None:
                raise RuntimeError(f"Encoder stack {stack_index} does not expose layers")
            for layer_index, layer in enumerate(layers):
                name = f"stack_{stack_index}_layer_{layer_index}"
                trace_hook_handles.append(
                    layer.register_forward_hook(encoder_layer_hook(name))
                )

        def predictor_rms_hook(_module, _inputs, output):
            if not torch.is_tensor(output):
                raise TypeError("Expected tensor from predictor")
            value = output.detach().float()
            encoder_layer_trace_buffer.setdefault("predictor_rms", []).append(
                float(value.square().mean().sqrt())
            )

        trace_hook_handles.append(model.decoder.register_forward_hook(predictor_rms_hook))

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Sentencepiece for text decoding
    sp = spm.SentencePieceProcessor()
    sp.load(model_paths["bpe_model"])

    # Feature extractor
    opts = kaldifeat.FbankOptions()
    opts.device = device
    opts.frame_opts.dither = 0
    opts.frame_opts.snip_edges = False
    opts.frame_opts.samp_freq = SAMPLE_RATE
    opts.mel_opts.num_bins = 80
    opts.mel_opts.high_freq = -400
    fbank = kaldifeat.Fbank(opts)

    decoding_graph = None
    if args.decoding_method == "fast_beam_search":
        decoding_graph = k2.trivial_graph(params.vocab_size - 1, device=device)

    # Transcribe each audio file
    with torch.no_grad():
        for audio_path in args.audio:
            trace_buffers["joiner_frames"] = []
            trace_buffers["activations"] = {}
            trace_buffers["predictor_states"] = []
            encoder_layer_trace_buffer = {"layers": {}, "predictor_rms": []}
            # CUDA operations are asynchronous; synchronize on both sides of
            # the timer so per-file latency includes completed device work.
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()

            # Load audio, resample if needed
            wave, sr = torchaudio.load(audio_path)
            if sr != SAMPLE_RATE:
                wave = torchaudio.functional.resample(wave, sr, SAMPLE_RATE)
            wave = wave[0].contiguous().to(device)
            audio_duration = wave.shape[0] / SAMPLE_RATE

            # Extract features
            features = fbank([wave])
            feature_lengths = torch.tensor([features[0].size(0)], device=device)
            features = pad_sequence(
                features, batch_first=True, padding_value=math.log(1e-10)
            )

            # Encode
            encoder_out, encoder_out_lens = model.forward_encoder(
                features, feature_lengths
            )

            # Decode
            if args.decoding_method == "greedy_search":
                hyp_tokens = greedy_search_batch(
                    model=model,
                    encoder_out=encoder_out,
                    encoder_out_lens=encoder_out_lens,
                )
            elif args.decoding_method == "modified_beam_search":
                hyp_tokens = modified_beam_search(
                    model=model,
                    encoder_out=encoder_out,
                    encoder_out_lens=encoder_out_lens,
                    beam=args.beam_size,
                )
            else:
                hyp_tokens = fast_beam_search_one_best_nonblank_ilme(
                    model=model,
                    decoding_graph=decoding_graph,
                    encoder_out=encoder_out,
                    encoder_out_lens=encoder_out_lens,
                    beam=args.fast_beam,
                    max_contexts=args.max_contexts,
                    max_states=args.max_states,
                    k2=k2,
                    torch=torch,
                    one_best_decoding=one_best_decoding,
                    get_texts=get_texts,
                    ilme_scale=args.ilme_scale,
                )

            # Convert tokens to text
            text = sp.decode(hyp_tokens[0])

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start
            rtf = elapsed / audio_duration if audio_duration > 0 else 0

            print(f"\n  File: {audio_path}")
            print(f"  Text: {text}")
            print(f"  Time: {elapsed:.2f}s | Audio: {audio_duration:.2f}s | RTF: {rtf:.3f}")
            print("RESULT_JSON:" + json.dumps({"file": str(audio_path), "text": text,
                  "elapsed_seconds": elapsed, "audio_seconds": audio_duration, "rtf": rtf}, ensure_ascii=False))
            if args.trace_encoder_layers_json:
                encoder_layer_trace_rows.append({
                    "file": str(audio_path),
                    "hypothesis": text,
                    "encoder_layer_activations": encoder_layer_trace_buffer["layers"],
                    "predictor_rms_by_update": encoder_layer_trace_buffer["predictor_rms"],
                })
            if args.trace_json:
                frames = trace_buffers["joiner_frames"]
                first_divergence = None
                if trace_bias_patch is not None:
                    first_divergence = next((x["joiner_call_index"] for x in frames if x["base_effective_id"] != x["counterfactual_effective_id"]), None)
                trace_rows.append({
                    "file": str(audio_path), "hypothesis": text,
                    "encoder_output_length": int(encoder_out_lens[0]),
                    "activations": trace_buffers["activations"],
                    "predictor_states": trace_buffers["predictor_states"],
                    "joiner_frames": frames,
                    "first_counterfactual_effective_argmax_divergence": first_divergence,
                })

    if args.trace_json:
        trace_path = Path(args.trace_json)
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        trace_path.write_text(json.dumps({
            "checkpoint": model_paths["checkpoint"],
            "counterfactual_bias_patch": args.trace_counterfactual_bias_patch,
            "counterfactual_is_read_only": True,
            "trace_scope": "encoder_embed per-frame activation summaries, aggregate final-encoder statistics, predictor output summaries paired with context token IDs, and joiner output logits during baseline greedy states",
            "items": trace_rows,
        }, ensure_ascii=False, indent=2) + "\n")
        print(f"TRACE_JSON_SAVED:{trace_path}")
    if args.trace_encoder_layers_json:
        layer_trace_path = Path(args.trace_encoder_layers_json)
        layer_trace_path.parent.mkdir(parents=True, exist_ok=True)
        layer_trace_path.write_text(
            json.dumps(encoder_layer_trace_rows, ensure_ascii=False, indent=2) + "\n"
        )
        print(f"ENCODER_LAYER_TRACE_SAVED:{layer_trace_path}")
    for handle in trace_hook_handles:
        handle.remove()


if __name__ == "__main__":
    main()
