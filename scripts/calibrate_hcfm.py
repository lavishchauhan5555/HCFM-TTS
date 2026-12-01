from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hcfm_tts.codec.mimi import MimiCodec
from hcfm_tts.config import Config
from hcfm_tts.data.dataset import ManifestDataset
from hcfm_tts.training.calibration import (
    ZCAAccumulator,
    estimate_decoder_sensitivity,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute persistent Mimi ZCA mean/covariance and decoder-Jacobian weights.",
    )
    parser.add_argument("--manifest", required=True, help="Training manifest CSV.")
    parser.add_argument(
        "--output",
        default="artifacts/calibration",
        help="Persistent calibration directory.",
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-utterances", type=int, default=None)
    parser.add_argument("--jacobian-utterances", type=int, default=64)
    parser.add_argument("--jacobian-frames", type=int, default=32)
    parser.add_argument("--probes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config.load(args.config).values
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    manifest = Path(args.manifest).resolve()
    dataset = ManifestDataset(manifest)
    if not len(dataset):
        raise ValueError("Training manifest is empty.")

    codec = MimiCodec(
        cfg["codec"]["hf_repo"],
        str(device),
        cfg["codec"]["num_codebooks"],
    )
    accumulator = ZCAAccumulator(str(device), codec.latent_dim)

    jacobian_acoustic = []
    jacobian_semantic = []
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 1337))
    indices = list(range(len(dataset)))
    random.Random(seed).shuffle(indices)
    if args.max_utterances is not None:
        indices = indices[: args.max_utterances]

    for position, index in enumerate(indices, start=1):
        item = dataset[index]
        waveform = item["waveform"].unsqueeze(0).to(device)
        features = codec.encode(waveform)

        acoustic = features.tiers[1] + features.tiers[2]
        accumulator.update(acoustic)

        if (
            len(jacobian_acoustic) < args.jacobian_utterances
            and acoustic.shape[1] >= args.jacobian_frames
        ):
            jacobian_acoustic.append(acoustic[:, : args.jacobian_frames].detach())
            jacobian_semantic.append(
                features.semantic_latent[:, : args.jacobian_frames].detach()
            )

        if position % 100 == 0:
            print(
                f"calibration progress: {position}/{len(indices)} utterances "
                f"{accumulator.count} latent frames",
            )

    calibration = accumulator.finish(
        float(cfg["flow"]["whitening_epsilon"]),
    )
    if not jacobian_acoustic:
        raise ValueError(
            "No utterance was long enough for the requested Jacobian frame count."
        )

    probes = (
        args.probes
        if args.probes is not None
        else int(cfg["flow"]["jacobian_probes"])
    )
    calibration.jacobian_weight = estimate_decoder_sensitivity(
        codec,
        calibration,
        torch.cat(jacobian_acoustic),
        torch.cat(jacobian_semantic),
        probes=probes,
        batch_size=int(cfg["flow"].get("jacobian_batch_size", 4)),
    )

    output_dir = Path(args.output)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    calibration_path = output_dir / "calibration.pt"
    torch.save(
        {
            key: getattr(calibration, key).detach().cpu()
            if getattr(calibration, key) is not None
            else None
            for key in (
                "mean",
                "whitening",
                "dewhitening",
                "jacobian_weight",
                "covariance",
            )
        },
        calibration_path,
    )
    torch.save(calibration.mean.detach().cpu(), output_dir / "mean.pt")
    torch.save(calibration.covariance.detach().cpu(), output_dir / "covariance.pt")
    torch.save(
        calibration.jacobian_weight.detach().cpu(),
        output_dir / "jacobian_weight.pt",
    )

    metadata = {
        "manifest": str(manifest),
        "config": str(Path(args.config).resolve()),
        "codec": cfg["codec"]["hf_repo"],
        "num_codebooks": int(cfg["codec"]["num_codebooks"]),
        "latent_dimension": codec.latent_dim,
        "utterances_processed": len(indices),
        "latent_frames": accumulator.count,
        "jacobian_utterances": len(jacobian_acoustic),
        "jacobian_frames_per_utterance": args.jacobian_frames,
        "hutchinson_probes": probes,
        "jacobian_batch_size": int(cfg["flow"].get("jacobian_batch_size", 4)),
        "whitening_epsilon": float(cfg["flow"]["whitening_epsilon"]),
        "seed": seed,
        "calibration_file": str(calibration_path),
    }
    metadata_path = output_dir / "calibration_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Saved calibration: {calibration_path}")
    print(f"Saved metadata: {metadata_path}")
    print(f"Saved mean: {output_dir / 'mean.pt'}")
    print(f"Saved covariance: {output_dir / 'covariance.pt'}")
    print(f"Saved Jacobian weights: {output_dir / 'jacobian_weight.pt'}")


if __name__ == "__main__":
    main()
