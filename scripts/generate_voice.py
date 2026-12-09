"""
High-quality Tamil + English (Thanglish) voiceover generator using IndicF5.

Why this script produces higher quality than naive generation:
1. Splits long reel scripts into short sentences so prosody never degrades.
2. Supports explicit [pause 0.4s] delivery tags (matching skill.txt).
3. Uses short crossfades and natural pauses between sentences.
4. Normalizes final output loudness (-16 LUFS, Instagram Reels standard) at 24 kHz WAV.

NOTE ON SCRIPT QUALITY:
IndicF5 gives its cleanest Tamil + English pronunciation when Tamil words are in Tamil script
and English words remain in English, e.g.:
  "இந்த photo-வ எடுக்கும்போது, light ரொம்ப fast-ஆ change ஆச்சு."
Pure romanized Thanglish needs the fine-tuned F5-TTS checkpoint instead
(see the f5-tts_infer-cli step printed by train_finetune.py).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
import torch
from transformers import AutoModel


REPO_ID = "ai4bharat/IndicF5"
SAMPLE_RATE = 24000
REEL_TARGET_LUFS = -16.0
PAUSE_TAG_RE = re.compile(r"\[pause\s+([0-9]*\.?[0-9]+)s\]", re.IGNORECASE)


def split_script_with_pauses(script: str, default_pause_sec: float = 0.28) -> list[tuple[str, float]]:
    """
    Split a script into (sentence_text, trailing_pause_seconds) items.
    Honors explicit [pause 0.4s] tags and sentence boundaries.
    """
    tokens = PAUSE_TAG_RE.split(script.strip())
    segments: list[tuple[str, float]] = []

    i = 0
    while i < len(tokens):
        chunk = tokens[i].strip()
        explicit_pause = float(tokens[i + 1]) if (i + 1) < len(tokens) else None

        if chunk:
            # Split long chunks on sentence punctuation so each call stays short & natural
            sentences = [s.strip() for s in re.split(r"(?<=[.!?।])\s+", chunk) if s.strip()]
            for idx, sent in enumerate(sentences):
                is_last = idx == len(sentences) - 1
                pause = explicit_pause if (is_last and explicit_pause is not None) else default_pause_sec
                segments.append((sent, pause))
        elif explicit_pause is not None and segments:
            prev_text, prev_pause = segments[-1]
            segments[-1] = (prev_text, prev_pause + explicit_pause)

        i += 2

    return segments


def to_float32(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio)
    if arr.dtype == np.int16:
        return arr.astype(np.float32) / 32768.0
    return arr.astype(np.float32)


def fade_edges(audio: np.ndarray, sr: int, fade_ms: float = 15.0) -> np.ndarray:
    """Apply subtle fade-in/out to prevent clicks at segment joins."""
    n = min(int(sr * fade_ms / 1000.0), len(audio) // 4)
    if n <= 1:
        return audio
    out = audio.copy()
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    out[:n] *= ramp
    out[-n:] *= ramp[::-1]
    return out


def normalize_for_reels(audio: np.ndarray, sr: int) -> np.ndarray:
    meter = pyln.Meter(sr)
    loudness = meter.integrated_loudness(audio)
    if np.isfinite(loudness):
        audio = pyln.normalize.loudness(audio, loudness, REEL_TARGET_LUFS)
    peak = np.max(np.abs(audio))
    limit = 10 ** (-1.0 / 20.0)  # -1 dBTP headroom for Instagram compression
    if peak > limit:
        audio = audio * (limit / peak)
    return audio.astype(np.float32)


def generate_voiceover(
    script_text: str,
    ref_audio_path: Path,
    ref_text: str,
    output_path: Path,
    default_pause_sec: float = 0.28,
) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {REPO_ID} on {device}...")
    if device == "cpu":
        print("Note: Running on CPU is slow. For fast generation, run this on Google Colab / Kaggle GPU.")

    model = AutoModel.from_pretrained(REPO_ID, trust_remote_code=True, low_cpu_mem_usage=False)
    if hasattr(model, "to"):
        model = model.to(device)

    segments = split_script_with_pauses(script_text, default_pause_sec=default_pause_sec)
    if not segments:
        raise ValueError("Script text is empty.")

    pieces: list[np.ndarray] = []
    for idx, (sentence, pause_sec) in enumerate(segments, start=1):
        print(f"[{idx}/{len(segments)}] Generating: {sentence}")
        with torch.inference_mode():
            wav = model(
                sentence,
                ref_audio_path=str(ref_audio_path),
                ref_text=ref_text.strip(),
            )
        wav = fade_edges(to_float32(wav), SAMPLE_RATE)
        pieces.append(wav)

        if idx < len(segments) and pause_sec > 0:
            pieces.append(np.zeros(int(pause_sec * SAMPLE_RATE), dtype=np.float32))

    full_audio = np.concatenate(pieces)
    full_audio = normalize_for_reels(full_audio, SAMPLE_RATE)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), full_audio, SAMPLE_RATE, subtype="PCM_16")
    print(f"\nSaved {output_path} ({len(full_audio) / SAMPLE_RATE:.2f}s @ {SAMPLE_RATE}Hz)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Tamil + English voiceover with IndicF5.")
    parser.add_argument("--ref-audio", type=Path, required=True, help="Clean 8-12s WAV of your voice.")
    parser.add_argument("--ref-text", type=str, required=True, help="Exact transcript of --ref-audio.")
    parser.add_argument("--text", type=str, help="Script text to speak.")
    parser.add_argument("--text-file", type=Path, help="Path to UTF-8 text file containing the script.")
    parser.add_argument("--out", type=Path, default=Path("out/voiceover.wav"), help="Output WAV path.")
    parser.add_argument("--pause", type=float, default=0.28, help="Default pause between sentences (seconds).")
    args = parser.parse_args()

    if args.text_file:
        script = args.text_file.read_text(encoding="utf-8")
    elif args.text:
        script = args.text
    else:
        raise SystemExit("Provide either --text or --text-file.")

    generate_voiceover(
        script_text=script,
        ref_audio_path=args.ref_audio,
        ref_text=args.ref_text,
        output_path=args.out,
        default_pause_sec=args.pause,
    )


if __name__ == "__main__":
    main()
