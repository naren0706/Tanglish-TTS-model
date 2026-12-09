"""
Audio preprocessing for high-quality TTS voice cloning and fine-tuning.

Quality in voice cloning depends heavily on clean input audio:
- 24 kHz mono float32/PCM16 WAV (native sample rate for IndicF5 & F5-TTS)
- High-pass filter at 80 Hz to remove mic rumble / AC hum
- Gentle spectral noise reduction (preserves natural voice warmth)
- Trim leading/trailing silence with natural breath padding
- Integrated loudness normalization (-18 LUFS) with -3 dB peak limiter
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import librosa
import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy.signal import butter, sosfiltfilt


def _import_noisereduce():
    """Import noisereduce without eagerly importing torch (unused here, very slow on Windows)."""
    had_torch = "torch" in sys.modules
    if not had_torch:
        sys.modules["torch"] = None  # type: ignore[assignment]
    try:
        import noisereduce as nr

        return nr
    finally:
        if not had_torch and sys.modules.get("torch") is None:
            sys.modules.pop("torch", None)


nr = _import_noisereduce()


TARGET_SR = 24000
TARGET_LUFS = -18.0
PEAK_LIMIT_DB = -3.0


def highpass_filter(audio: np.ndarray, sr: int, cutoff_hz: float = 80.0) -> np.ndarray:
    """Remove low-frequency rumble and mic handling noise."""
    sos = butter(4, cutoff_hz, btype="highpass", fs=sr, output="sos")
    return sosfiltfilt(sos, audio).astype(np.float32)


def normalize_loudness(audio: np.ndarray, sr: int, target_lufs: float = TARGET_LUFS) -> np.ndarray:
    """Normalize integrated loudness and softly cap peaks to avoid clipping."""
    meter = pyln.Meter(sr)
    loudness = meter.integrated_loudness(audio)
    if np.isfinite(loudness):
        audio = pyln.normalize.loudness(audio, loudness, target_lufs)

    peak_limit = 10 ** (PEAK_LIMIT_DB / 20.0)
    max_val = np.max(np.abs(audio))
    if max_val > peak_limit:
        audio = audio * (peak_limit / max_val)
    return audio.astype(np.float32)


def clean_audio_file(
    input_path: Path,
    output_path: Path,
    denoise: bool = True,
    trim_silence: bool = True,
    denoise_strength: float = 0.65,
) -> float:
    """Clean a single audio file and return its final duration in seconds."""
    audio, _ = librosa.load(str(input_path), sr=TARGET_SR, mono=True)

    # 1. Remove low-end rumble
    audio = highpass_filter(audio, TARGET_SR, cutoff_hz=80.0)

    # 2. Gentle noise reduction (keep <= 0.7 to avoid metallic artifacts)
    if denoise:
        audio = nr.reduce_noise(
            y=audio,
            sr=TARGET_SR,
            prop_decrease=denoise_strength,
            stationary=True,
        ).astype(np.float32)

    # 3. Trim leading/trailing silence, keeping 120ms natural padding
    if trim_silence:
        trimmed, _ = librosa.effects.trim(audio, top_db=32)
        pad = np.zeros(int(0.12 * TARGET_SR), dtype=np.float32)
        audio = np.concatenate([pad, trimmed, pad])

    # 4. Loudness normalize
    audio = normalize_loudness(audio, TARGET_SR)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), audio, TARGET_SR, subtype="PCM_16")
    return len(audio) / TARGET_SR


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean audio for IndicF5 / F5-TTS.")
    parser.add_argument("input", type=Path, help="Input audio file or folder of audio files.")
    parser.add_argument("output", type=Path, help="Output WAV file or output folder.")
    parser.add_argument("--no-denoise", action="store_true", help="Disable noise reduction.")
    parser.add_argument("--no-trim", action="store_true", help="Disable silence trimming.")
    parser.add_argument(
        "--denoise-strength",
        type=float,
        default=0.65,
        help="Noise reduction strength 0.0-1.0 (default: 0.65 for natural voice).",
    )
    args = parser.parse_args()

    if args.input.is_file():
        dur = clean_audio_file(
            args.input,
            args.output,
            denoise=not args.no_denoise,
            trim_silence=not args.no_trim,
            denoise_strength=args.denoise_strength,
        )
        print(f"Saved {args.output} ({dur:.2f}s @ {TARGET_SR}Hz mono)")
        if dur < 5.0 or dur > 15.0:
            print("Tip: For best zero-shot reference quality, keep reference clips between 8s and 12s.")
    elif args.input.is_dir():
        exts = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}
        files = sorted(p for p in args.input.iterdir() if p.suffix.lower() in exts)
        if not files:
            raise SystemExit(f"No audio files found in {args.input}")

        total_dur = 0.0
        for f in files:
            out_file = args.output / f"{f.stem}.wav"
            dur = clean_audio_file(
                f,
                out_file,
                denoise=not args.no_denoise,
                trim_silence=not args.no_trim,
                denoise_strength=args.denoise_strength,
            )
            total_dur += dur
            flag = " [WARN: ideal clip is 3-15s]" if (dur < 3.0 or dur > 15.0) else ""
            print(f"{f.name} -> {out_file.name} ({dur:.2f}s){flag}")

        print(f"\nDone: {len(files)} clips, total {total_dur / 60:.2f} minutes.")
    else:
        raise SystemExit(f"Input not found: {args.input}")


if __name__ == "__main__":
    main()
