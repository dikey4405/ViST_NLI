from __future__ import annotations

import argparse
import logging

from .config import load_config


def main(pipeline_name, stage):
    parser = argparse.ArgumentParser(description=f"{pipeline_name}: {stage}")
    parser.add_argument("--config", required=True)
    if stage in {"cache", "extract"}:
        parser.add_argument("--split", required=True, choices=("train", "dev", "test"))
    if stage == "cache":
        parser.add_argument("--modality", choices=("text", "speech", "all"), default="all")
    if stage == "validate":
        parser.add_argument("--splits", nargs="+", choices=("train", "dev", "test"), default=["train", "dev", "test"])
    args = parser.parse_args()
    config = load_config(args.config, expected_pipeline=pipeline_name)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if stage == "cache":
        from .cache_store import cache_embeddings
        for modality in (("text", "speech") if args.modality == "all" else (args.modality,)):
            cache_embeddings(config, args.split, modality)
    elif stage == "align":
        from .alignment import train_alignment
        train_alignment(config)
    elif stage == "extract":
        from .features import extract_features
        extract_features(config, args.split)
    elif stage == "validate":
        from .features import validate_features
        validate_features(config, tuple(args.splits))
    else:
        raise ValueError(f"Unknown stage: {stage}")
