#!/usr/bin/env python
"""
Synthesize a fixed Vietnamese test set from a checkpoint and compute metrics.

This is meant to be run periodically during training to track quality
progression. The same test sentences are synthesized from each checkpoint,
producing a directly comparable set of WAVs you can listen to side by side.

Test set design (recommended in vi_test_sentences.txt):
  - Tone minimal pairs: ma má mà mả mã mạ
  - Numbers and dates
  - Foreign loanwords / proper nouns
  - Long sentences with multiple clauses
  - Questions vs statements
  - Common phrases for naturalness

Metrics computed (optional, set in config):
  - UTMOS (objective MOS predictor)
  - WER via PhoWhisper (transcript-audio agreement)

Usage:
    python synth_validation.py --config config_finetune.yaml \\
                               --checkpoint ckpts/.../model_30000.pt
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import yaml

logger = logging.getLogger("synth_validation")


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def load_manifest() -> dict:
        manifest_path = Path(".f5tts_manifest.json").resolve()
        if not manifest_path.exists():
            print(f"Manifest not found: {manifest_path}")
            print("Run prepare_for_training.py first.")
            sys.exit(1)
        with open(manifest_path) as f:
            return json.load(f)

def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# -----------------------------------------------------------------------------
# Default Vietnamese test sentences (used if test_sentences_file doesn't exist)
# -----------------------------------------------------------------------------

DEFAULT_VI_TEST_SENTENCES = [
    # Tone minimal pairs (critical for Vietnamese quality)
    "Tôi mua một cái ma cho mẹ.",
    "Cô ấy có một mái tóc màu nâu.",
    "Ngày mai trời sẽ nắng đẹp.",

    # Numbers, dates, currencies
    "Hôm nay là ngày hai mươi tháng năm năm hai nghìn không trăm hai mươi sáu.",
    "Giá vé là một trăm năm mươi nghìn đồng.",
    "Số điện thoại của tôi là không chín tám bảy sáu năm bốn ba hai một.",

    # Foreign loanwords / brand names
    "Tôi đang dùng máy tính laptop của hãng Apple.",
    "Tài khoản email của tôi là tên thường gọi đuôi gờ-meo chấm com.",

    # Long compound sentences
    "Mặc dù trời mưa rất to, anh ấy vẫn quyết định đi làm để hoàn thành dự án quan trọng đúng hạn.",
    "Trong cuộc họp ngày hôm qua, giám đốc đã thông báo về kế hoạch mở rộng công ty sang thị trường nước ngoài.",

    # Questions vs statements
    "Bạn đã ăn sáng chưa?",
    "Hôm nay bạn cảm thấy thế nào?",
    "Tôi rất thích uống cà phê đen vào buổi sáng.",

    # Conversational / expressive
    "Ôi trời ơi, sao mà đẹp quá vậy!",
    "Cảm ơn bạn rất nhiều vì đã giúp đỡ tôi.",
]


def load_test_sentences(path: str | Path) -> list[str]:
    """Load test sentences. If file doesn't exist, write defaults and use them."""
    p = Path(path)
    if not p.exists():
        logger.info(f"  {p} does not exist; writing default Vietnamese test set")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            "\n".join(DEFAULT_VI_TEST_SENTENCES) + "\n",
            encoding="utf-8",
        )
    sentences = [
        line.strip()
        for line in p.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    logger.info(f"  loaded {len(sentences)} test sentences from {p}")
    return sentences


# -----------------------------------------------------------------------------
# Synthesis (uses F5-TTS inference API)
# -----------------------------------------------------------------------------

@dataclass
class SynthesisResult:
    sentence_id: str
    text: str
    output_wav: str
    duration_sec: float
    rtf: float          # real-time factor (synthesis_time / audio_duration)


def synthesize_test_set(
    cfg: dict,
    checkpoint_path: Path,
    sentences: list[str],
    out_dir: Path,
) -> list[SynthesisResult]:
    """
    Synthesize each test sentence using F5-TTS inference.

    F5-TTS exposes inference helpers under `f5_tts.infer.utils_infer`. Names
    are stable in recent versions but exact arg names may shift; this code
    targets the documented API.
    """
    import time
    import soundfile as sf
    import torch
    from cached_path import cached_path
    from f5_tts.infer.utils_infer import (
        preprocess_ref_audio_text,
        load_vocoder,
        load_model,
        infer_process,
    )
    from f5_tts.model import DiT

    val_cfg = cfg["validation"]
    ref_audio_path = Path(val_cfg["ref_audio"])
    ref_text = val_cfg["ref_text"]

    if not ref_audio_path.exists():
        raise FileNotFoundError(f"Reference audio not found: {ref_audio_path}")
    if not ref_text or "TRANSCRIPT" in ref_text:
        raise ValueError(
            "validation.ref_text in config is still the placeholder. "
            "Edit the config to put the actual transcript of your reference audio."
        )

    # Vocab path: same vocab the model was trained with
    manifest = load_manifest()
    f5_data_dir = Path(manifest["f5tts_data_dir"])
    vocab_path = f5_data_dir / "vocab.txt"
    if not vocab_path.exists():
        vocab_path = Path(manifest["vocab_file"])
    logger.info(f"Loading checkpoint: {checkpoint_path}")
    logger.info(f"Loading vocoder: vocos")
    vocoder = load_vocoder()

    # F5TTS_v1_Base architecture (must match the checkpoint)
    model_cfg = dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4)
    model = load_model(
        DiT,
        model_cfg,
        ckpt_path=str(checkpoint_path),
        mel_spec_type="vocos",
        vocab_file=str(vocab_path),
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Synthesizing {len(sentences)} sentences -> {out_dir}")

    # Preprocess reference once
    ref_audio, ref_text = preprocess_ref_audio_text(str(ref_audio_path), ref_text)

    results: list[SynthesisResult] = []
    for i, sentence in enumerate(sentences):
        sid = f"val_{i:03d}"
        out_wav = out_dir / f"{sid}.wav"

        t_start = time.time()
        try:
            wave, sr, _ = infer_process(
                ref_audio,
                ref_text,
                sentence,
                model,
                vocoder,
                cross_fade_duration=0.15,
                nfe_step=32,
                speed=1.0,
            )
        except Exception as e:
            logger.error(f"  [{sid}] synthesis FAILED: {e!r}")
            continue
        elapsed = time.time() - t_start

        wave_np = np.asarray(wave, dtype=np.float32) if not isinstance(wave, np.ndarray) else wave
        duration = len(wave_np) / sr
        sf.write(str(out_wav), wave_np, sr, subtype="PCM_16")

        rtf = elapsed / max(duration, 1e-3)
        logger.info(f"  [{sid}] {duration:.1f}s in {elapsed:.1f}s "
                    f"(RTF={rtf:.2f}) | {sentence[:60]}...")

        results.append(SynthesisResult(
            sentence_id=sid,
            text=sentence,
            output_wav=str(out_wav),
            duration_sec=round(duration, 3),
            rtf=round(rtf, 3),
        ))

    return results


# -----------------------------------------------------------------------------
# Objective metrics (UTMOS + ASR-WER)
# -----------------------------------------------------------------------------

def compute_metrics(cfg: dict, results: list[SynthesisResult]) -> dict:
    """Compute UTMOS and ASR-WER over the synthesized clips."""
    val_cfg = cfg["validation"]
    if not val_cfg.get("compute_metrics", True):
        logger.info("  metrics disabled in config")
        return {}

    metrics: dict = {}

    # UTMOS
    try:
        utmos_scores = _compute_utmos([r.output_wav for r in results])
        for r, score in zip(results, utmos_scores):
            r.__dict__["utmos"] = round(float(score), 3)
        metrics["utmos_mean"] = float(np.mean(utmos_scores))
        metrics["utmos_min"] = float(np.min(utmos_scores))
        metrics["utmos_median"] = float(np.median(utmos_scores))
    except Exception as e:
        logger.warning(f"  UTMOS failed: {e!r}")

    # WER via PhoWhisper
    try:
        wer_scores = _compute_wer(
            [r.output_wav for r in results],
            [r.text for r in results],
            asr_model=val_cfg.get("asr_model", "vinai/PhoWhisper-large"),
        )
        for r, wer in zip(results, wer_scores):
            r.__dict__["wer"] = round(float(wer), 3)
        metrics["wer_mean"] = float(np.mean(wer_scores))
        metrics["wer_max"] = float(np.max(wer_scores))
        metrics["wer_median"] = float(np.median(wer_scores))
    except Exception as e:
        logger.warning(f"  WER failed: {e!r}")

    return metrics


def _compute_utmos(audio_paths: list[str]) -> list[float]:
    import torch
    import torchaudio

    predictor = torch.hub.load(
        "tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True,
    )
    predictor.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    predictor = predictor.to(device)

    scores = []
    with torch.no_grad():
        for p in audio_paths:
            wav, sr = torchaudio.load(p)
            if wav.shape[0] > 1:
                wav = wav.mean(dim=0, keepdim=True)
            if sr != 16000:
                wav = torchaudio.functional.resample(wav, sr, 16000)
            wav = wav.to(device)
            scores.append(float(predictor(wav, 16000).item()))
    return scores


def _compute_wer(audio_paths: list[str], reference_texts: list[str],
                 asr_model: str) -> list[float]:
    import torch
    from transformers import pipeline
    import jiwer

    device = 0 if torch.cuda.is_available() else -1
    dtype = torch.float16 if device == 0 else torch.float32
    asr = pipeline(
        "automatic-speech-recognition",
        model=asr_model,
        device=device,
        torch_dtype=dtype,
        chunk_length_s=30,
        return_timestamps=False,
        generate_kwargs={"language": "vi", "task": "transcribe"},
    )

    normalize = jiwer.Compose([
        jiwer.ToLowerCase(),
        jiwer.RemovePunctuation(),
        jiwer.RemoveMultipleSpaces(),
        jiwer.Strip(),
        jiwer.ReduceToListOfListOfWords(),
    ])

    wers = []
    for path, ref in zip(audio_paths, reference_texts):
        try:
            hyp = asr(path)
            hyp_text = (hyp.get("text") or "").strip() if isinstance(hyp, dict) else ""
            wer = jiwer.wer(
                reference=ref,
                hypothesis=hyp_text,
                reference_transform=normalize,
                hypothesis_transform=normalize,
            )
        except Exception:
            wer = 1.0
        wers.append(float(wer))
    return wers


# -----------------------------------------------------------------------------
# Reporting
# -----------------------------------------------------------------------------

def write_report(out_dir: Path, results: list[SynthesisResult],
                 metrics: dict, checkpoint_path: Path) -> None:
    report = {
        "checkpoint": str(checkpoint_path),
        "n_samples": len(results),
        "metrics": metrics,
        "samples": [r.__dict__ for r in results],
    }
    report_path = out_dir / "validation_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    summary_path = out_dir / "summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"Checkpoint: {checkpoint_path}\n")
        f.write(f"Samples synthesized: {len(results)}\n")
        if metrics:
            f.write("\nMetrics:\n")
            for k, v in metrics.items():
                f.write(f"  {k}: {v:.3f}\n")
        f.write("\nPer-sample:\n")
        for r in results:
            f.write(f"  [{r.sentence_id}] {r.text}\n")
            extra = []
            if hasattr(r, "utmos"): extra.append(f"UTMOS={r.__dict__['utmos']}")
            if hasattr(r, "wer"):   extra.append(f"WER={r.__dict__['wer']}")
            if extra: f.write(f"           {' | '.join(extra)}\n")

    logger.info(f"Report written: {report_path}")
    logger.info(f"Summary:        {summary_path}")
    if metrics:
        for k, v in metrics.items():
            logger.info(f"  {k}: {v:.3f}")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Validation synthesis from a checkpoint.")
    parser.add_argument("--config", required=True, help="Path to config_finetune.yaml")
    parser.add_argument("--checkpoint", required=True, help="Path to .pt or .safetensors")
    parser.add_argument("--no-metrics", action="store_true",
                        help="Skip UTMOS/WER computation (synthesis only)")
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)
    if args.no_metrics:
        cfg["validation"]["compute_metrics"] = False
    if not Path(args.checkpoint).is_absolute():
        manifest = load_manifest()
        candidate = Path(manifest["f5tts_ckpts_dir"]) / args.checkpoint
        if candidate.exists():
            args.checkpoint = str(candidate)
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        logger.error(f"Checkpoint not found: {checkpoint_path}")
        sys.exit(1)

    sentences = load_test_sentences(cfg["validation"]["test_sentences_file"])

    # Output dir tagged by checkpoint name
    base_out = Path(cfg["validation"]["output_dir"])
    out_dir = base_out / checkpoint_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Synthesizing -> {out_dir}")
    results = synthesize_test_set(cfg, checkpoint_path, sentences, out_dir)

    if not results:
        logger.error("No samples were synthesized.")
        sys.exit(1)

    metrics = compute_metrics(cfg, results)
    write_report(out_dir, results, metrics, checkpoint_path)


if __name__ == "__main__":
    main()