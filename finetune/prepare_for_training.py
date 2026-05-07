#!/usr/bin/env python
"""
Prepare F5-TTS finetuning environment.

Steps:
  1. Download Vietnamese pretrained F5-TTS checkpoint + vocab from HF Hub.
  2. Convert prepared_dataset/ (LJSpeech format from prior stage) into
     F5-TTS's expected Arrow dataset format.
  3. Verify the final directory structure is correct.

This script is idempotent — re-running it skips work already done.

Usage:
    python prepare_for_training.py --config config_finetune.yaml
"""

from __future__ import annotations
 
import argparse
import json
import logging
import shutil
import subprocess
import sys
from importlib.resources import files
from pathlib import Path
 
import yaml
 
logger = logging.getLogger("prepare_for_training")
 
 
def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
 
 
def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
 
 
# -----------------------------------------------------------------------------
# Discover F5-TTS install root
# -----------------------------------------------------------------------------
 
def get_f5tts_root() -> Path:
    """Find the F5-TTS install root that `load_dataset` and `finetune_cli`
    will use as the base for `data/` and `ckpts/`.
 
    F5-TTS computes paths as `files("f5_tts").joinpath("../../<x>")`, so
    the root is two levels above the f5_tts package directory.
    """
    try:
        import f5_tts  # noqa: F401
    except ImportError as e:
        logger.error(
            "Cannot import f5_tts. Install F5-TTS in editable mode:\n"
            "    git clone https://github.com/SWivid/F5-TTS.git\n"
            "    cd F5-TTS && pip install -e ."
        )
        raise
 
    f5_pkg = Path(str(files("f5_tts")))
    root = (f5_pkg / ".." / "..").resolve()
 
    # Sanity: editable installs from a clone have src/f5_tts and the root has
    # a pyproject.toml or setup.py. site-packages installs do NOT have these.
    indicators = [root / "pyproject.toml", root / "setup.py", root / "src"]
    if not any(p.exists() for p in indicators):
        logger.error(
            f"F5-TTS appears to be installed non-editably (no pyproject.toml or src/ at {root}).\n"
            f"This is incompatible: F5-TTS hardcodes data and checkpoint paths\n"
            f"relative to its package location. Reinstall from a clone:\n"
            f"    pip uninstall f5-tts\n"
            f"    git clone https://github.com/SWivid/F5-TTS.git\n"
            f"    cd F5-TTS && pip install -e ."
        )
        sys.exit(1)
 
    return root
 
 
# -----------------------------------------------------------------------------
# Step 1: download pretrained checkpoint
# -----------------------------------------------------------------------------
 
def download_pretrained(cfg: dict) -> tuple[Path, Path]:
    """Download Vietnamese F5-TTS pretrained model and vocab from HF Hub."""
    from huggingface_hub import hf_hub_download
 
    p_cfg = cfg["pretrained"]
    repo_id = p_cfg["hf_repo"]
    model_filename = p_cfg["model_filename"]
    vocab_filename = p_cfg["vocab_filename"]
    local_dir = Path(p_cfg["local_dir"]).resolve()
    local_dir.mkdir(parents=True, exist_ok=True)
 
    model_local = local_dir / model_filename
    vocab_local = local_dir / vocab_filename
 
    if model_local.exists() and vocab_local.exists():
        logger.info(f"  [skip] {repo_id} already at {local_dir}")
        return model_local, vocab_local
 
    logger.info(f"Downloading {model_filename} from {repo_id}...")
    model_path = hf_hub_download(repo_id=repo_id, filename=model_filename, local_dir=str(local_dir))
 
    logger.info(f"Downloading {vocab_filename} from {repo_id}...")
    vocab_path = hf_hub_download(repo_id=repo_id, filename=vocab_filename, local_dir=str(local_dir))
 
    logger.info(f"  model: {model_path}")
    logger.info(f"  vocab: {vocab_path}")
    return Path(model_path), Path(vocab_path)
 
 
def verify_vocab_for_vietnamese(vocab_path: Path) -> None:
    """Sanity-check that the vocab includes Vietnamese tone characters."""
    vocab_text = vocab_path.read_text(encoding="utf-8")
    must_have = ["à", "á", "ả", "ã", "ạ", "ế", "ệ", "đ", "ơ", "ư"]
    missing = [c for c in must_have if c not in vocab_text]
    if missing:
        logger.error(f"  vocab is missing Vietnamese tone chars: {missing}")
        logger.error(f"  Did you point at a non-Vietnamese checkpoint? Aborting.")
        sys.exit(1)
    logger.info(f"  vocab verified: contains all expected Vietnamese tone chars")
 
 
# -----------------------------------------------------------------------------
# Step 2: convert prepared dataset to F5-TTS Arrow format (UPSTREAM-COMPATIBLE)
# -----------------------------------------------------------------------------
 
def convert_to_f5tts_format(cfg: dict, vocab_path: Path, f5_root: Path) -> Path:
    """
    Run upstream `f5_tts.train.datasets.prepare_csv_wavs` correctly.
 
    Upstream expects:
      - Positional args: <csv_path> <out_dir>
      - csv_path is a FILE (metadata.csv) with header `audio_file|text` and
        absolute paths.
      - It writes raw.arrow + duration.json + vocab.txt to out_dir.
      - In finetune mode (default unless --pretrain), it COPIES the Chinese
        pinyin vocab over your output vocab.txt. We overwrite it back below.
 
    Output goes to: {f5_root}/data/{dataset_name}_{tokenizer}/
    (the location F5-TTS load_dataset() reads from).
    """
    prepared_dir = Path(cfg["data"]["prepared_dir"]).resolve()
    metadata_csv = prepared_dir / "metadata.csv"
 
    if not metadata_csv.exists():
        raise FileNotFoundError(
            f"{metadata_csv} not found. Run the data prep stage first."
        )
 
    # Verify the metadata.csv is in upstream format (header + absolute paths)
    _verify_metadata_format(metadata_csv)
 
    dataset_name = cfg["data"]["dataset_name"]
    tokenizer = cfg["data"]["tokenizer"]
    f5_data_dir = (f5_root / "data" / f"{dataset_name}_{tokenizer}").resolve()
 
    arrow_path = f5_data_dir / "raw.arrow"
    duration_path = f5_data_dir / "duration.json"
    if arrow_path.exists() and duration_path.exists():
        logger.info(f"  [skip] {f5_data_dir} already prepared")
    else:
        f5_data_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Converting {metadata_csv} -> {f5_data_dir}")
        cmd = [
            sys.executable, "-m", "f5_tts.train.datasets.prepare_csv_wavs",
            str(metadata_csv),       # positional: input CSV file
            str(f5_data_dir),        # positional: output directory
            # NOTE: do NOT pass --pretrain; we are finetuning. Without it,
            # is_finetune=True (default), which copies the Chinese pinyin vocab
            # over the output. We fix that below.
        ]
        logger.info(f"  $ {' '.join(cmd)}")
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(
                f"prepare_csv_wavs failed with exit {e.returncode}.\n"
                f"  Verify that F5-TTS is installed and the CSV format is "
                f"`audio_file|text` with absolute paths."
            ) from e
 
    # CRITICAL: overwrite vocab.txt with the Vietnamese vocab.
    # Upstream prepare_csv_wavs.py with is_finetune=True copies
    # f5_tts/../../data/Emilia_ZH_EN_pinyin/vocab.txt into our out_dir.
    # That's the wrong vocab for Vietnamese — it'd produce garbled synthesis.
    out_vocab = f5_data_dir / "vocab.txt"
    if not out_vocab.exists() or out_vocab.read_bytes() != vocab_path.read_bytes():
        shutil.copy2(vocab_path, out_vocab)
        logger.info(f"  overwrote {out_vocab} with Vietnamese vocab "
                    f"(upstream had copied the pinyin vocab — that's wrong for VI)")
 
    return f5_data_dir
 
 
def _verify_metadata_format(metadata_csv: Path) -> None:
    """Check that metadata.csv has the upstream-required header and absolute paths."""
    with open(metadata_csv, "r", encoding="utf-8-sig") as f:
        first_line = f.readline().rstrip("\n")
        second_line = f.readline().rstrip("\n")
 
    if not first_line.startswith("audio_file|text"):
        raise ValueError(
            f"{metadata_csv} does not start with header `audio_file|text`.\n"
            f"  Got: {first_line!r}\n"
            f"  Re-run the data prep stage with the updated stage_5_finalize."
        )
 
    if not second_line:
        raise ValueError(f"{metadata_csv} has no data rows.")
 
    audio_path = second_line.split("|", 1)[0]
    if not audio_path.startswith("/"):
        raise ValueError(
            f"{metadata_csv} has non-absolute audio paths (got {audio_path!r}).\n"
            f"  Upstream prepare_csv_wavs.py requires absolute paths.\n"
            f"  Re-run the data prep stage with the updated stage_5_finalize."
        )
 
    logger.info(f"  metadata.csv format OK")
 
 
# -----------------------------------------------------------------------------
# Step 3: verify everything is ready
# -----------------------------------------------------------------------------
 
def verify_setup(cfg: dict, model_path: Path, vocab_path: Path,
                 f5_data_dir: Path, f5_root: Path) -> None:
    """Final sanity check + write a manifest the other scripts can read."""
    logger.info("Verifying final setup...")
 
    dataset_name = cfg["data"]["dataset_name"]
    f5_ckpts_dir = f5_root / "ckpts" / dataset_name
 
    checks = {
        "F5-TTS root":         f5_root,
        "Pretrained model":    model_path,
        "Vocab file":          vocab_path,
        "F5-TTS data dir":     f5_data_dir,
        "Arrow dataset":       f5_data_dir / "raw.arrow",
        "Duration file":       f5_data_dir / "duration.json",
        "Vocab in data dir":   f5_data_dir / "vocab.txt",
    }
 
    failed = []
    for name, path in checks.items():
        if not Path(path).exists():
            failed.append(f"{name}: {path}")
            logger.error(f"  MISSING: {name} at {path}")
        else:
            size_mb = (Path(path).stat().st_size / 1024**2) if Path(path).is_file() else 0
            extra = f" ({size_mb:.1f} MB)" if size_mb > 0 else ""
            logger.info(f"  OK: {name}{extra}")
 
    if failed:
        raise RuntimeError(f"Setup verification failed: {len(failed)} missing item(s)")
 
    # Stats from duration.json
    duration_file = f5_data_dir / "duration.json"
    with open(duration_file) as f:
        durations = json.load(f).get("duration", [])
    if durations:
        total_h = sum(durations) / 3600
        n = len(durations)
        logger.info(f"  Dataset: {n} clips, {total_h:.2f} hours, mean clip {sum(durations)/n:.2f}s")
 
    # Write a manifest the other scripts (train.py, monitor.py, synth_validation.py)
    # use to discover the F5-TTS-controlled paths without re-deriving them.
    manifest = {
        "f5tts_root": str(f5_root),
        "f5tts_data_dir": str(f5_data_dir),
        "f5tts_ckpts_dir": str(f5_ckpts_dir),
        "pretrained_model": str(model_path),
        "vocab_file": str(vocab_path),
        "dataset_name": dataset_name,
        "tokenizer": cfg["data"]["tokenizer"],
    }
    manifest_path = Path(".f5tts_manifest.json").resolve()
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    logger.info(f"  manifest: {manifest_path}")
 
    logger.info(f"  (checkpoints will be saved by F5-TTS to: {f5_ckpts_dir})")
    logger.info("Setup complete. Run train.py to start finetuning.")
 
 
# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
 
def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare F5-TTS finetuning environment.")
    parser.add_argument("--config", required=True, help="Path to finetune config.yaml")
    args = parser.parse_args()
 
    setup_logging()
    cfg = load_config(args.config)
 
    logger.info("========== Step 0: Find F5-TTS install root ==========")
    f5_root = get_f5tts_root()
    logger.info(f"  F5-TTS root: {f5_root}")
 
    logger.info("========== Step 1: Download pretrained checkpoint ==========")
    model_path, vocab_path = download_pretrained(cfg)
    verify_vocab_for_vietnamese(vocab_path)
 
    logger.info("========== Step 2: Convert dataset to F5-TTS Arrow format ==========")
    f5_data_dir = convert_to_f5tts_format(cfg, vocab_path, f5_root)
 
    logger.info("========== Step 3: Verify setup ==========")
    verify_setup(cfg, model_path, vocab_path, f5_data_dir, f5_root)
 
 
if __name__ == "__main__":
    main()