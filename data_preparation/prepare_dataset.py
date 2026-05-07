#!/usr/bin/env python
"""
F5-TTS Vietnamese Single-Speaker Data Preparation Pipeline.

Input:  HuggingFace dataset with `audio` and `text` fields.
Output: F5-TTS finetuning-ready dataset (24 kHz mono WAVs + metadata.csv).

Stages (each is idempotent and resumable):
  1. Load HF dataset + audio preprocessing (resample, mono, loudness-normalize, trim)
  2. Vietnamese text normalization (vinorm)
  3. ASR verification with PhoWhisper (transcript-audio agreement)
  4. Quality filtering (UTMOS, SNR, WER thresholds)
  5. Finalize (LJSpeech-style metadata + train/val split)

Usage:
    # Run the entire pipeline
    python prepare_dataset.py --config config.yaml

    # Run specific stages (e.g. after editing thresholds in stage 4)
    python prepare_dataset.py --config config.yaml --stages 4,5

    # Force re-run of a stage that has cached output
    python prepare_dataset.py --config config.yaml --stages 3 --force-rerun

    # Quick smoke test on first 50 samples
    # (set dataset.max_samples: 50 in config.yaml first)
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

# torch is imported lazily inside stages 3 and 4 (the only stages that need it)
# so that --help and stages 1-2 work without a torch install.

logger = logging.getLogger("f5tts_data_prep")


# =============================================================================
# Utilities
# =============================================================================

def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_logging(level: str, work_dir: Path) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    fmt = "%(asctime)s | %(levelname)s | %(message)s"
    handlers = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(work_dir / "data_prep.log", encoding="utf-8"),
    ]
    logging.basicConfig(level=level, format=fmt, handlers=handlers, force=True)


def stage_already_done(out_path: Path, force: bool) -> bool:
    if out_path.exists() and not force:
        logger.info(f"  [skip] {out_path.name} exists. Use --force-rerun to redo.")
        return True
    return False


# =============================================================================
# STAGE 1: Load HuggingFace dataset + audio preprocessing
# =============================================================================
# Reads:  HuggingFace Hub
# Writes: work/processed_audio/*.wav
#         work/01_audio_processed.csv  (id, audio_path, duration_sec, raw_text)
# =============================================================================

def stage_1_load_and_process_audio(cfg: dict, work_dir: Path) -> None:
    """Stream HF dataset, resample to 24 kHz mono, loudness-normalize, trim silence.

    Drops clips outside [min_duration_sec, max_duration_sec]. Long-form audio
    needs to be pre-segmented before this pipeline (use Silero VAD or similar).
    """
    out_csv = work_dir / "01_audio_processed.csv"
    if stage_already_done(out_csv, cfg.get("_force_rerun", False)):
        return

    # Lazy imports so missing optional deps don't block earlier stages
    from datasets import load_dataset, Audio
    import librosa
    import pyloudnorm as pyln
    import soundfile as sf

    proc_dir = work_dir / "processed_audio"
    proc_dir.mkdir(parents=True, exist_ok=True)

    ds_cfg = cfg["dataset"]
    target_sr = cfg["audio"]["target_sample_rate"]
    target_lufs = cfg["audio"]["target_loudness_lufs"]
    min_dur = cfg["audio"]["min_duration_sec"]
    max_dur = cfg["audio"]["max_duration_sec"]
    trim_top_db = cfg["audio"]["trim_top_db"]
    apply_peak_limit = cfg["audio"]["apply_peak_limit"]

    logger.info(f"Loading {ds_cfg['hf_name']} (split={ds_cfg.get('hf_split', 'train')})...")
    load_kwargs = {
        "path": ds_cfg["hf_name"],
        "split": ds_cfg.get("hf_split", "train"),
    }
    if ds_cfg.get("hf_subset"):
        load_kwargs["name"] = ds_cfg["hf_subset"]
    if ds_cfg.get("hf_token"):
        load_kwargs["token"] = ds_cfg["hf_token"]

    ds = load_dataset(**load_kwargs)
    audio_field = ds_cfg.get("audio_field", "audio")
    text_field = ds_cfg.get("text_field", "text")

    # Cast at original sample rate; we resample manually for control
    if audio_field in ds.features and not isinstance(ds.features[audio_field], Audio):
        ds = ds.cast_column(audio_field, Audio())

    max_samples = ds_cfg.get("max_samples")
    n_samples = min(len(ds), max_samples) if max_samples else len(ds)
    logger.info(f"  Will process {n_samples} samples")

    meter = pyln.Meter(target_sr)

    rows = []
    drops = {
        "empty_text": 0,
        "empty_audio": 0,
        "too_short": 0,
        "too_long": 0,
        "load_error": 0,
        "norm_error": 0,
    }

    iterator = tqdm(range(n_samples), desc="Stage 1: audio")
    for idx in iterator:
        sample = ds[idx]
        utt_id = f"utt_{idx:08d}"

        text = sample.get(text_field, "") or ""
        text = text.strip()
        if not text:
            drops["empty_text"] += 1
            continue

        try:
            audio = sample[audio_field]
            wav = np.asarray(audio["array"], dtype=np.float32)
            sr = int(audio["sampling_rate"])
        except Exception as e:
            logger.warning(f"  load error on {utt_id}: {e!r}")
            drops["load_error"] += 1
            continue

        if len(wav) == 0:
            drops["empty_audio"] += 1
            continue

        # ---- to mono ----
        if wav.ndim > 1:
            wav = wav.mean(axis=1).astype(np.float32)

        # ---- resample ----
        if sr != target_sr:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)
            sr = target_sr

        # ---- trim leading/trailing silence ----
        wav, _ = librosa.effects.trim(wav, top_db=trim_top_db)

        # ---- duration filter ----
        duration = len(wav) / sr
        if duration < min_dur:
            drops["too_short"] += 1
            continue
        if duration > max_dur:
            drops["too_long"] += 1
            continue

        # ---- loudness normalization (ITU-R BS.1770) ----
        try:
            loudness = meter.integrated_loudness(wav)
            if np.isfinite(loudness):
                wav = pyln.normalize.loudness(wav, loudness, target_lufs)
        except Exception as e:
            logger.debug(f"  loudness norm failed for {utt_id}: {e!r}")
            drops["norm_error"] += 1
            # don't drop; keep the un-normalized audio

        # ---- peak limiting ----
        if apply_peak_limit:
            peak = float(np.abs(wav).max())
            if peak > 0.99:
                wav = wav * (0.99 / peak)

        out_path = proc_dir / f"{utt_id}.wav"
        sf.write(str(out_path), wav, sr, subtype="PCM_16")

        rows.append({
            "id": utt_id,
            "audio_path": str(out_path),
            "duration_sec": round(float(duration), 3),
            "raw_text": text,
        })

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)

    total_h = df["duration_sec"].sum() / 3600 if len(df) else 0.0
    logger.info(f"Stage 1 done: kept {len(df)} clips ({total_h:.2f}h)")
    logger.info(f"  drops: {drops}")


# =============================================================================
# STAGE 2: Vietnamese text normalization
# =============================================================================
# Reads:  work/01_audio_processed.csv
# Writes: work/02_text_normalized.csv  (+ `text` column)
# =============================================================================

def stage_2_text_normalization(cfg: dict, work_dir: Path) -> None:
    """Normalize Vietnamese text: expand numbers/dates/abbreviations to spoken form.

    Uses `vinorm` (industry-standard Vietnamese TTS normalization). Preserves
    diacritics — verifying this is critical because losing tone marks silently
    is the #1 way Vietnamese TTS pipelines break.
    """
    out_csv = work_dir / "02_text_normalized.csv"
    if stage_already_done(out_csv, cfg.get("_force_rerun", False)):
        return

    df = pd.read_csv(work_dir / "01_audio_processed.csv")

    apply_vinorm = cfg["text"]["apply_vinorm"]
    lowercase = cfg["text"]["lowercase"]
    strip_chars = cfg["text"].get("strip_chars", "") or ""
    min_chars = cfg["text"]["min_chars"]
    max_chars = cfg["text"]["max_chars"]

    if apply_vinorm:
        try:
            from vinorm import TTSnorm
        except ImportError:
            logger.error("vinorm not installed. Install with: pip install vinorm")
            raise

    # Vietnamese diacritic sanity check: this string MUST round-trip unchanged
    diacritic_canary = "Tôi yêu tiếng Việt với dấu sắc, huyền, hỏi, ngã, nặng"
    if apply_vinorm:
        canary_out = TTSnorm(diacritic_canary, unknown=False, lower=False, rule=False)
        if "ế" not in canary_out or "ệ" not in canary_out:
            logger.error(f"  Diacritic canary failed! vinorm output: {canary_out!r}")
            logger.error("  Your vinorm install may be broken. Aborting.")
            raise RuntimeError("Vietnamese diacritics not preserved by vinorm")
        logger.info(f"  Diacritic canary OK: {canary_out!r}")

    out_texts = []
    drops = {"norm_error": 0, "too_short": 0, "too_long": 0, "lost_diacritics": 0}

    for raw in tqdm(df["raw_text"].tolist(), desc="Stage 2: text"):
        try:
            if apply_vinorm:
                text = TTSnorm(str(raw), unknown=False, lower=lowercase, rule=False)
            else:
                text = str(raw)

            text = " ".join(text.split())  # collapse whitespace
            if lowercase:
                text = text.lower()
            for ch in strip_chars:
                text = text.replace(ch, "")
            text = text.strip()
        except Exception as e:
            logger.debug(f"  norm error: {e!r} on text: {str(raw)[:80]}")
            out_texts.append(None)
            drops["norm_error"] += 1
            continue

        # Sanity: if raw had Vietnamese diacritics but normalized doesn't, something broke
        if _has_vietnamese_tones(str(raw)) and not _has_vietnamese_tones(text):
            out_texts.append(None)
            drops["lost_diacritics"] += 1
            continue

        if len(text) < min_chars:
            out_texts.append(None)
            drops["too_short"] += 1
            continue
        if len(text) > max_chars:
            out_texts.append(None)
            drops["too_long"] += 1
            continue

        out_texts.append(text)

    df["text"] = out_texts
    before = len(df)
    df = df.dropna(subset=["text"]).reset_index(drop=True)
    df.to_csv(out_csv, index=False)
    logger.info(f"Stage 2 done: {len(df)}/{before} kept, drops: {drops}")


def _has_vietnamese_tones(s: str) -> bool:
    """True if `s` contains any Vietnamese tone-marked or special characters."""
    tone_chars = set("àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ"
                     "ÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴĐ")
    return any(c in tone_chars for c in s)


# =============================================================================
# STAGE 3: ASR verification with PhoWhisper
# =============================================================================
# Reads:  work/02_text_normalized.csv
# Writes: work/03_asr_verified.csv  (+ asr_text, wer columns)
# =============================================================================

def stage_3_asr_verification(cfg: dict, work_dir: Path) -> None:
    """Transcribe each clip with PhoWhisper and compute WER vs the given text.

    WER is the most reliable signal for transcript-audio drift — clips with
    high WER almost always have something wrong (wrong transcript, truncated
    audio, wrong file). We log WER but don't filter here; filtering happens in
    stage 4 alongside other quality metrics.
    """
    out_csv = work_dir / "03_asr_verified.csv"
    if stage_already_done(out_csv, cfg.get("_force_rerun", False)):
        return

    df = pd.read_csv(work_dir / "02_text_normalized.csv")

    if not cfg["asr_verification"]["enabled"]:
        logger.info("Stage 3 skipped (disabled in config).")
        df["asr_text"] = ""
        df["wer"] = 0.0
        df.to_csv(out_csv, index=False)
        return

    from transformers import pipeline
    import jiwer
    import torch

    model_name = cfg["asr_verification"]["model"]
    batch_size = int(cfg["asr_verification"]["batch_size"])
    language = cfg["asr_verification"].get("language", "vi")
    device = 0 if torch.cuda.is_available() else -1
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    logger.info(f"  Loading {model_name} on {'cuda' if device == 0 else 'cpu'}...")
    asr = pipeline(
        task="automatic-speech-recognition",
        model=model_name,
        device=device,
        torch_dtype=dtype,
        chunk_length_s=30,
        return_timestamps=False,
        generate_kwargs={"language": language, "task": "transcribe"},
    )

    # Vietnamese-friendly normalization for fair WER comparison.
    # We compare lowercased, punctuation-stripped versions but DO NOT strip diacritics.
    wer_normalize = jiwer.Compose([
        jiwer.ToLowerCase(),
        jiwer.RemovePunctuation(),
        jiwer.RemoveMultipleSpaces(),
        jiwer.Strip(),
        jiwer.ReduceToListOfListOfWords(),
    ])

    audio_paths = df["audio_path"].tolist()
    ref_texts = df["text"].tolist()

    asr_texts: list[str] = []
    wers: list[float] = []

    for i in tqdm(range(0, len(audio_paths), batch_size), desc="Stage 3: ASR"):
        batch = audio_paths[i:i + batch_size]
        try:
            results = asr(batch, batch_size=batch_size)
            if isinstance(results, dict):
                results = [results]
        except Exception as e:
            logger.warning(f"  ASR batch error at {i}: {e!r}")
            results = [{"text": ""} for _ in batch]

        for j, result in enumerate(results):
            hyp = (result.get("text") or "").strip()
            ref = ref_texts[i + j]
            try:
                wer = jiwer.wer(
                    reference=ref,
                    hypothesis=hyp,
                    reference_transform=wer_normalize,
                    hypothesis_transform=wer_normalize,
                )
            except Exception:
                wer = 1.0
            asr_texts.append(hyp)
            wers.append(float(wer))

    df["asr_text"] = asr_texts
    df["wer"] = wers
    df.to_csv(out_csv, index=False)

    median_wer = df["wer"].median()
    pct_clean = (df["wer"] < cfg["asr_verification"]["max_wer"]).mean() * 100
    logger.info(f"Stage 3 done: median WER={median_wer:.3f}, "
                f"{pct_clean:.1f}% under threshold")


# =============================================================================
# STAGE 4: Quality filtering (UTMOS + SNR + WER)
# =============================================================================
# Reads:  work/03_asr_verified.csv
# Writes: work/04_quality_metrics.csv  (all clips + metrics, no filtering applied)
#         work/04_quality_filtered.csv (filtered subset)
# =============================================================================

def stage_4_quality_filtering(cfg: dict, work_dir: Path) -> None:
    """Compute UTMOS and SNR per clip, then apply all quality thresholds."""
    metrics_csv = work_dir / "04_quality_metrics.csv"
    filtered_csv = work_dir / "04_quality_filtered.csv"

    force = cfg.get("_force_rerun", False)
    if filtered_csv.exists() and not force:
        logger.info(f"  [skip] {filtered_csv.name} exists. Use --force-rerun to redo.")
        return

    df = pd.read_csv(work_dir / "03_asr_verified.csv")

    # ---- compute UTMOS ----
    if cfg["quality"]["compute_utmos"]:
        if "utmos" not in df.columns or force:
            df["utmos"] = _compute_utmos_batch(df["audio_path"].tolist())
    else:
        df["utmos"] = float("nan")

    # ---- compute SNR ----
    if cfg["quality"]["compute_snr"]:
        if "snr_db" not in df.columns or force:
            df["snr_db"] = [
                _estimate_snr(p, sr=cfg["audio"]["target_sample_rate"])
                for p in tqdm(df["audio_path"], desc="Stage 4: SNR")
            ]
    else:
        df["snr_db"] = float("nan")

    # Save full metrics (useful for inspection / re-tuning thresholds)
    df.to_csv(metrics_csv, index=False)

    # ---- apply filters ----
    before = len(df)
    drops = {"high_wer": 0, "low_utmos": 0, "low_snr": 0}
    keep = pd.Series([True] * len(df), index=df.index)

    if cfg["asr_verification"]["enabled"]:
        max_wer = cfg["asr_verification"]["max_wer"]
        bad = df["wer"] > max_wer
        drops["high_wer"] = int(bad.sum())
        keep &= ~bad

    if cfg["quality"]["compute_utmos"]:
        min_utmos = cfg["quality"]["utmos_threshold"]
        bad = df["utmos"] < min_utmos
        drops["low_utmos"] = int(bad.sum())
        keep &= ~bad

    if cfg["quality"]["compute_snr"]:
        min_snr = cfg["audio"]["min_snr_db"]
        bad = df["snr_db"] < min_snr
        drops["low_snr"] = int(bad.sum())
        keep &= ~bad

    filtered = df[keep].reset_index(drop=True)
    filtered.to_csv(filtered_csv, index=False)

    total_h = filtered["duration_sec"].sum() / 3600 if len(filtered) else 0.0
    logger.info(f"Stage 4 done: {len(filtered)}/{before} kept ({total_h:.2f}h)")
    logger.info(f"  drops: {drops}")
    if cfg["quality"]["compute_utmos"]:
        logger.info(f"  utmos:   median={filtered['utmos'].median():.2f}, "
                    f"min={filtered['utmos'].min():.2f}")
    if cfg["quality"]["compute_snr"]:
        logger.info(f"  snr_db:  median={filtered['snr_db'].median():.1f}, "
                    f"min={filtered['snr_db'].min():.1f}")


def _compute_utmos_batch(audio_paths: list[str]) -> list[float]:
    """UTMOS22 strong: a learned MOS predictor. Model expects 16 kHz mono input."""
    import torch
    import torchaudio

    logger.info("  Loading UTMOS22 predictor (one-time download)...")
    predictor = torch.hub.load(
        "tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True
    )
    predictor.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    predictor = predictor.to(device)

    scores: list[float] = []
    with torch.no_grad():
        for p in tqdm(audio_paths, desc="Stage 4: UTMOS"):
            try:
                wav, sr = torchaudio.load(p)
                if wav.shape[0] > 1:
                    wav = wav.mean(dim=0, keepdim=True)
                if sr != 16000:
                    wav = torchaudio.functional.resample(wav, sr, 16000)
                wav = wav.to(device)
                score = predictor(wav, 16000)
                scores.append(float(score.item()))
            except Exception as e:
                logger.warning(f"  UTMOS error on {p}: {e!r}")
                scores.append(0.0)
    return scores


def _estimate_snr(audio_path: str, sr: int, frame_ms: int = 50) -> float:
    """Rough SNR estimate from frame-RMS percentile ratio.

    P95 of frame RMS approximates speech level; P10 approximates the noise floor.
    Not lab-grade but reliable for ranking / thresholding clips.
    """
    import soundfile as sf
    try:
        wav, file_sr = sf.read(audio_path, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        actual_sr = file_sr or sr

        frame_n = max(1, int(frame_ms / 1000 * actual_sr))
        n_frames = len(wav) // frame_n
        if n_frames < 4:
            return 0.0

        rms = np.array([
            np.sqrt(np.mean(wav[k * frame_n:(k + 1) * frame_n] ** 2) + 1e-12)
            for k in range(n_frames)
        ])
        signal = float(np.percentile(rms, 95))
        noise = float(np.percentile(rms, 10)) + 1e-8
        return float(20 * np.log10(signal / noise))
    except Exception as e:
        logger.warning(f"  SNR error on {audio_path}: {e!r}")
        return 0.0


# =============================================================================
# STAGE 5: Finalize for F5-TTS
# =============================================================================
# Reads:  work/04_quality_filtered.csv
# Writes: <output_dir>/wavs/*.wav
#         <output_dir>/metadata.csv         (all kept clips, LJSpeech-style)
#         <output_dir>/metadata_train.csv
#         <output_dir>/metadata_val.csv
#         <output_dir>/data_stats.json
# =============================================================================

def stage_5_finalize(cfg: dict, work_dir: Path) -> None:
    """Copy/symlink WAVs into output_dir and write F5-TTS-compatible metadata.
 
    Output format (matching upstream `prepare_csv_wavs.py` requirements):
        audio_file|text
        /abs/path/to/wavs/utt_00000000.wav|<transcript>
    """
    df = pd.read_csv(work_dir / "04_quality_filtered.csv")
 
    # ---- empty-dataset guard ----
    if len(df) == 0:
        logger.error(
            "No clips survived filtering. Nothing to finalize.\n"
            "  Inspect work/04_quality_metrics.csv to see metric distributions,\n"
            "  then loosen thresholds in config.yaml (utmos_threshold, max_wer,\n"
            "  min_snr_db) and re-run stage 4 with --force-rerun."
        )
        sys.exit(1)
 
    out_dir = Path(cfg["output"]["output_dir"]).resolve()
    wav_dir = (out_dir / cfg["output"]["audio_subdir"]).resolve()
    wav_dir.mkdir(parents=True, exist_ok=True)
    copy_audio = cfg["output"]["copy_audio"]
 
    rows = []
    for r in tqdm(df.itertuples(), total=len(df), desc="Stage 5: copy"):
        src = Path(r.audio_path).resolve()
        dst = wav_dir / src.name
        if dst.exists():
            dst.unlink()
        if copy_audio:
            shutil.copy2(src, dst)
        else:
            dst.symlink_to(src)
        rows.append({
            "audio_file": str(dst),                  # ABSOLUTE path required by upstream
            "audio_id": src.stem,                    # kept for our own bookkeeping
            "text": r.text,
            "duration_sec": float(r.duration_sec),
        })
 
    final = pd.DataFrame(rows)
 
    # ---- shuffle and split ----
    train_frac = cfg["output"]["train_frac"]
    seed = cfg["output"]["split_seed"]
    final = final.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n_train = int(len(final) * train_frac)
    train = final.iloc[:n_train].reset_index(drop=True)
    val = final.iloc[n_train:].reset_index(drop=True)
 
    # ---- write F5-TTS-compatible metadata.csv (header + absolute paths) ----
    _write_meta_f5tts(final, out_dir / "metadata.csv")
    _write_meta_f5tts(train, out_dir / "metadata_train.csv")
    _write_meta_f5tts(val,   out_dir / "metadata_val.csv")
 
    # ---- stats (guarded for empty splits, just in case) ----
    def _opt(series, fn, default=0.0):
        return float(fn(series)) if len(series) else float(default)
 
    stats = {
        "total_clips": int(len(final)),
        "train_clips": int(len(train)),
        "val_clips":   int(len(val)),
        "total_hours": _opt(final["duration_sec"], lambda s: s.sum() / 3600),
        "mean_duration_sec":   _opt(final["duration_sec"], lambda s: s.mean()),
        "median_duration_sec": _opt(final["duration_sec"], lambda s: s.median()),
        "min_duration_sec":    _opt(final["duration_sec"], lambda s: s.min()),
        "max_duration_sec":    _opt(final["duration_sec"], lambda s: s.max()),
        "sample_rate": cfg["audio"]["target_sample_rate"],
    }
    with open(out_dir / "data_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
 
    logger.info(f"Stage 5 done: {len(final)} clips ({stats['total_hours']:.2f}h)")
    logger.info(f"  train={len(train)}, val={len(val)}")
    logger.info(f"  output dir: {out_dir}")
    logger.info(f"  metadata:   {out_dir / 'metadata.csv'}  (F5-TTS format)")
 
 
def _write_meta_f5tts(df_part: pd.DataFrame, path: Path) -> None:
    """Write metadata in the format upstream F5-TTS prepare_csv_wavs.py expects:
        line 1: audio_file|text         <-- header is REQUIRED
        line N: /abs/path/to/wav|text   <-- absolute path is REQUIRED
    """
    with open(path, "w", encoding="utf-8") as f:
        f.write("audio_file|text\n")
        for r in df_part.itertuples():
            # Defensive: forbid pipe character in text since it's our delimiter
            text = str(r.text).replace("|", "/")
            f.write(f"{r.audio_file}|{text}\n")


# =============================================================================
# Main
# =============================================================================

STAGES = {
    "1": stage_1_load_and_process_audio,
    "2": stage_2_text_normalization,
    "3": stage_3_asr_verification,
    "4": stage_4_quality_filtering,
    "5": stage_5_finalize,
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="F5-TTS Vietnamese single-speaker data prep pipeline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--config", required=True, help="Path to config.yaml")
    parser.add_argument("--stages", default="all",
                        help="Comma-separated stage numbers (1-5) or 'all'")
    parser.add_argument("--force-rerun", action="store_true",
                        help="Re-run stages even if their cached output exists")
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg["_force_rerun"] = args.force_rerun

    work_dir = Path(cfg.get("work_dir", "./work"))
    work_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(cfg.get("logging", {}).get("level", "INFO"), work_dir)

    if args.stages == "all":
        to_run = list(STAGES.keys())
    else:
        to_run = [s.strip() for s in args.stages.split(",")]
        for s in to_run:
            if s not in STAGES:
                logger.error(f"Unknown stage: {s}. Valid: {list(STAGES)}")
                sys.exit(1)

    for s in to_run:
        logger.info(f"========== STAGE {s} ==========")
        STAGES[s](cfg, work_dir)

    logger.info("Pipeline complete.")


if __name__ == "__main__":
    main()