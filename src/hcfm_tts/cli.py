from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
import torchaudio

from .training.calibration import LatentCalibration, ZCAAccumulator, estimate_decoder_sensitivity
from .codec.mimi import MimiCodec
from .config import Config
from .data.dataset import ManifestDataset
from .data.prepare import prepare_dataset
from .data.text import XVoiceTextTokenizer, validate_checkpoint_text_vocab
from .inference.synthesize import synthesize
from .models.hcfm_dit import HCFMDiT
from .training.train import train
from .training.distributed import destroy_distributed, initialize_distributed


def _config(path):
    return Config.load(path).values


def prepare_main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    cfg = _config(args.config)
    dataset = ManifestDataset(args.manifest)
    codec = MimiCodec(cfg["codec"]["hf_repo"], args.device, cfg["codec"]["num_codebooks"])
    prepare_dataset(dataset, codec, args.output)


def calibrate_main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-utterances", type=int, help="Optional cap; by default use the full calibration manifest.")
    parser.add_argument("--jacobian-utterances", type=int, default=64)
    parser.add_argument("--jacobian-frames", type=int, default=32)
    parser.add_argument("--probes", type=int, help="Hutchinson probes for decoder-Jacobian sensitivity.")
    args = parser.parse_args()
    cfg = _config(args.config)
    if args.probes is not None:
        if args.probes <= 0:
            parser.error("--probes must be positive")
        cfg["flow"]["jacobian_probes"] = args.probes
    dataset = ManifestDataset(args.manifest)
    codec = MimiCodec(cfg["codec"]["hf_repo"], args.device, cfg["codec"]["num_codebooks"])
    accumulator = ZCAAccumulator(args.device, codec.latent_dim)
    jacobian_acoustic, jacobian_semantic = [], []
    indices = list(range(len(dataset)))
    random.Random(cfg.get("seed", 1337)).shuffle(indices)
    if args.max_utterances is not None:
        indices = indices[:args.max_utterances]
    for i in indices:
        waveform = dataset[i]["waveform"].unsqueeze(0).to(args.device)
        features = codec.encode(waveform)
        acoustic = features.tiers[1] + features.tiers[2]
        semantic = features.semantic_latent
        accumulator.update(acoustic)
        frames = args.jacobian_frames
        if len(jacobian_acoustic) < args.jacobian_utterances and acoustic.shape[1] >= frames:
            jacobian_acoustic.append(acoustic[:, :frames].detach())
            jacobian_semantic.append(semantic[:, :frames].detach())
    calibration = accumulator.finish(cfg["flow"]["whitening_epsilon"])
    if not jacobian_acoustic:
        raise ValueError("No utterance was long enough for the requested Jacobian calibration frame count.")
    calibration.jacobian_weight = estimate_decoder_sensitivity(
        codec, calibration, torch.cat(jacobian_acoustic), torch.cat(jacobian_semantic),
        probes=cfg["flow"]["jacobian_probes"], batch_size=cfg["flow"].get("jacobian_batch_size", 4),
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {key: getattr(calibration, key).cpu() if getattr(calibration, key) is not None
         else None
         for key in ("mean", "whitening", "dewhitening", "jacobian_weight", "covariance")},
        args.output,
    )
    metadata = {"manifest": str(Path(args.manifest).resolve()), "utterances": len(indices),
                "latent_frames": accumulator.count, "jacobian_utterances": len(jacobian_acoustic),
                "jacobian_frames": args.jacobian_frames, "hutchinson_probes": cfg["flow"]["jacobian_probes"]}
    Path(args.output).with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def train_main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--cache", default="data/cache")
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=100000)
    checkpoint_group = parser.add_mutually_exclusive_group()
    checkpoint_group.add_argument(
        "--resume",
        help="Resume an HCFM checkpoint with optimizer, scheduler, and RNG state.",
    )
    checkpoint_group.add_argument(
        "--init-from",
        help="Initialize model weights from an HCFM checkpoint with a fresh optimizer.",
    )
    freeze_group = parser.add_mutually_exclusive_group()
    freeze_group.add_argument(
        "--freeze-pretrained",
        dest="freeze_pretrained",
        action="store_true",
        help="Freeze tensors transferred from the X-Voice checkpoint.",
    )
    freeze_group.add_argument(
        "--unfreeze-pretrained",
        dest="freeze_pretrained",
        action="store_false",
        help="Train all transferred X-Voice tensors.",
    )
    parser.set_defaults(freeze_pretrained=None)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    cfg = _config(args.config)
    if args.freeze_pretrained is not None:
        cfg["train"]["freeze_pretrained"] = args.freeze_pretrained
    distributed = initialize_distributed(args.device)
    try:
        train(
            cfg,
            args.manifest,
            args.cache,
            args.calibration,
            args.output,
            args.steps,
            device=str(distributed.device),
            resume=args.resume,
            init_from=args.init_from,
            rank=distributed.rank,
            world_size=distributed.world_size,
            local_rank=distributed.local_rank,
        )
    finally:
        destroy_distributed(distributed)


def infer_main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--language", default="en", help="X-Voice language code, e.g. en, fr, zh")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    cfg = _config(args.config)
    device = torch.device(args.device)
    model_cfg = dict(cfg["model"])
    text_tokenizer = XVoiceTextTokenizer.from_config(model_cfg)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    validate_checkpoint_text_vocab(checkpoint, text_tokenizer, model_cfg.get("languages"))
    model_cfg["text_vocab"] = text_tokenizer.vocab_size
    model = HCFMDiT(512, model_cfg["dim"], model_cfg["depth"], model_cfg["heads"], model_cfg["ff_mult"],
                    model_cfg["text_vocab"], model_cfg["semantic_vocab"], model_cfg["dropout"],
                    model_cfg.get("languages")).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    codec = MimiCodec(cfg["codec"]["hf_repo"], args.device, cfg["codec"]["num_codebooks"])
    calibration = LatentCalibration(**checkpoint["calibration"])
    reference, sr = torchaudio.load(args.reference)
    if sr != 24000:
        reference = torchaudio.functional.resample(reference, sr, 24000)
    wav = synthesize(model, codec, calibration, args.text, reference, args.duration,
                     args.steps or cfg["inference"]["steps"],
                     text_cfg=cfg["inference"]["text_cfg"], audio_cfg=cfg["inference"]["audio_cfg"],
                     remask_rate=cfg["flow"]["remask_rate"], remask_start=cfg["flow"]["remask_start"],
                     remask_end=cfg["flow"]["remask_end"],
                     remask_confidence_threshold=cfg["flow"]["remask_confidence_threshold"],
                     language=args.language, ipa_backend=cfg["train"].get("ipa_backend", "grapheme"),
                     text_tokenizer=text_tokenizer)
    torchaudio.save(args.output, wav[0].cpu(), 24000)


def module_main():
    parser = argparse.ArgumentParser(prog="python -m hcfm_tts.cli")
    parser.add_argument("command", choices=("prepare", "calibrate", "train", "infer"))
    args, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0], *remaining]
    {
        "prepare": prepare_main,
        "calibrate": calibrate_main,
        "train": train_main,
        "infer": infer_main,
    }[args.command]()


if __name__ == "__main__":
    module_main()
