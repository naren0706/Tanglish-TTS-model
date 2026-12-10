"""Batch-generate audio clips from a line-by-line script using the ElevenLabs TTS API.

Reads lines from a text file (default: ../data/recording_script.txt), skips blank lines
and '#' comments, sends each line to ElevenLabs, saves the audio as 0001.wav, 0002.wav, ...,
and writes a matching transcripts.txt (filename.wav|text).

Quick start:
  1. Copy .env.example to .env and set ELEVENLABS_API_KEY and ELEVENLABS_VOICE_ID.
  2. Preview character count first:
       python dataset_generation/generate_audio.py --dry-run
  3. Test with 3 lines before running the full script:
       python dataset_generation/generate_audio.py --limit 3
  4. Generate all lines (automatically resumes if interrupted):
       python dataset_generation/generate_audio.py
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import time
import wave
from pathlib import Path

import librosa
import numpy as np
import requests
import soundfile as sf


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_INPUT = PROJECT_ROOT / "data" / "recording_script.txt"
DEFAULT_OUT = SCRIPT_DIR / "output"
TARGET_SR = 24000

API_BASE = "https://api.elevenlabs.io/v1/text-to-speech"


def load_dotenv(env_path: Path) -> None:
    """Load KEY=VALUE pairs from a .env file into os.environ without overwriting existing vars."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def read_script_lines(input_path: Path) -> list[str]:
    """Read non-empty, non-comment lines from the input script."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input script not found: {input_path}")
    lines: list[str] = []
    for raw_line in input_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line and not line.startswith("#"):
            lines.append(line)
    return lines


def audio_bytes_to_wav(audio_bytes: bytes, output_format: str, wav_path: Path, target_sr: int = TARGET_SR) -> float:
    """Decode ElevenLabs response bytes (MP3 or PCM) and save as 24 kHz mono PCM16 WAV."""
    if output_format.startswith("pcm_"):
        # ElevenLabs PCM formats are signed 16-bit little-endian mono, e.g. pcm_24000
        src_sr = int(output_format.split("_", 1)[1])
        pcm = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        if src_sr != target_sr:
            pcm = librosa.resample(pcm, orig_sr=src_sr, target_sr=target_sr)
        audio = pcm.astype(np.float32)
    else:
        # Decode compressed formats (e.g. mp3_44100_128) via soundfile/librosa
        data, src_sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        if src_sr != target_sr:
            data = librosa.resample(data, orig_sr=src_sr, target_sr=target_sr)
        audio = data.astype(np.float32)

    wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(wav_path), audio, target_sr, subtype="PCM_16")
    return len(audio) / target_sr


def save_raw_audio(audio_bytes: bytes, output_format: str, raw_dir: Path, stem: str) -> Path:
    """Optionally save the exact raw bytes returned by ElevenLabs."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    if output_format.startswith("mp3_"):
        path = raw_dir / f"{stem}.mp3"
        path.write_bytes(audio_bytes)
        return path
    if output_format.startswith("pcm_"):
        sr = int(output_format.split("_", 1)[1])
        path = raw_dir / f"{stem}.wav"
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(audio_bytes)
        return path
    ext = output_format.split("_", 1)[0]
    path = raw_dir / f"{stem}.{ext}"
    path.write_bytes(audio_bytes)
    return path


def synthesize_line(
    session: requests.Session,
    api_key: str,
    voice_id: str,
    text: str,
    model_id: str,
    output_format: str,
    voice_settings: dict[str, float | bool] | None,
    max_retries: int = 4,
    timeout_sec: int = 60,
) -> bytes:
    """Call ElevenLabs Text-to-Speech API for a single line with retry on rate limits / transient errors."""
    url = f"{API_BASE}/{voice_id}"
    headers = {
        "xi-api-key": api_key,
        "Content-Type": "application/json",
        "Accept": "audio/mpeg" if output_format.startswith("mp3_") else "*/*",
    }
    params = {"output_format": output_format}
    payload: dict[str, object] = {
        "text": text,
        "model_id": model_id,
    }
    if voice_settings is not None:
        payload["voice_settings"] = voice_settings

    for attempt in range(1, max_retries + 1):
        try:
            resp = session.post(url, headers=headers, params=params, json=payload, timeout=timeout_sec)
        except requests.RequestException as exc:
            if attempt == max_retries:
                raise RuntimeError(f"Network error after {max_retries} attempts: {exc}") from exc
            wait = 2.0**attempt
            print(f"  Network error ({exc}), retrying in {wait:.1f}s...")
            time.sleep(wait)
            continue

        if resp.status_code == 200:
            return resp.content

        # Retry on rate limit or temporary server errors
        if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
            retry_after = resp.headers.get("Retry-After")
            wait = float(retry_after) if retry_after and retry_after.isdigit() else (2.0**attempt)
            print(f"  HTTP {resp.status_code}, retrying in {wait:.1f}s...")
            time.sleep(wait)
            continue

        # Surface detailed ElevenLabs error message immediately on fatal errors (401/400/402/403)
        try:
            detail = resp.json()
        except ValueError:
            detail = resp.text[:400]
        raise RuntimeError(f"ElevenLabs API error (HTTP {resp.status_code}): {detail}")

    raise RuntimeError("Failed to synthesize audio after retries.")


def write_transcripts(transcripts_path: Path, entries: list[tuple[str, str]]) -> None:
    """Write transcripts.txt in 'filename.wav|transcript' format."""
    transcripts_path.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(f"{name}|{text.replace('|', ' ')}\n" for name, text in entries)
    transcripts_path.write_text(content, encoding="utf-8")


def main() -> None:
    load_dotenv(SCRIPT_DIR / ".env")

    parser = argparse.ArgumentParser(
        description="Send each line of a script to ElevenLabs TTS and save numbered audio clips."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Text file with one line per clip.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output folder (default: dataset_generation/output).")
    parser.add_argument("--api-key", type=str, default=os.environ.get("ELEVENLABS_API_KEY", ""), help="ElevenLabs API key.")
    parser.add_argument("--voice-id", type=str, default=os.environ.get("ELEVENLABS_VOICE_ID", ""), help="ElevenLabs Voice ID.")
    parser.add_argument(
        "--model-id",
        type=str,
        default=os.environ.get("ELEVENLABS_MODEL_ID") or "eleven_multilingual_v2",
        help="ElevenLabs model ID (default: eleven_multilingual_v2).",
    )
    parser.add_argument(
        "--output-format",
        type=str,
        default="mp3_44100_128",
        help="ElevenLabs output_format query param (default: mp3_44100_128; Pro tier also supports pcm_24000).",
    )
    parser.add_argument(
        "--use-voice-defaults",
        action="store_true",
        help="Omit voice_settings so ElevenLabs uses the defaults saved on your cloned voice.",
    )
    parser.add_argument("--stability", type=float, default=0.50, help="Voice stability 0.0-1.0 (default: 0.50).")
    parser.add_argument("--similarity-boost", type=float, default=0.75, help="Similarity boost 0.0-1.0 (default: 0.75).")
    parser.add_argument("--style", type=float, default=0.0, help="Style exaggeration 0.0-1.0 (default: 0.0).")
    parser.add_argument("--speed", type=float, default=1.0, help="Speech speed 0.7-1.2 (default: 1.0).")
    parser.add_argument("--start", type=int, default=1, help="1-based line number to start from (default: 1).")
    parser.add_argument("--limit", type=int, default=0, help="Max number of lines to process (0 = all).")
    parser.add_argument("--delay", type=float, default=0.5, help="Pause in seconds between API calls (default: 0.5).")
    parser.add_argument("--keep-raw", action="store_true", help="Also save raw downloaded files in output/raw/.")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate files that already exist.")
    parser.add_argument("--dry-run", action="store_true", help="Show line and character count without calling the API.")
    args = parser.parse_args()

    all_lines = read_script_lines(args.input)
    if not all_lines:
        raise SystemExit(f"No usable lines found in {args.input}")

    start_idx = max(1, args.start)
    indexed_lines = list(enumerate(all_lines, start=1))[start_idx - 1 :]
    if args.limit > 0:
        indexed_lines = indexed_lines[: args.limit]

    total_chars = sum(len(text) for _, text in indexed_lines)
    print(f"Script      : {args.input}")
    print(f"Selected    : {len(indexed_lines)} lines (of {len(all_lines)} total)")
    print(f"Characters  : {total_chars:,}")
    print(f"Model / Fmt : {args.model_id} / {args.output_format}")
    print(f"Output dir  : {args.out.resolve()}")

    if args.dry_run:
        print("\nDry run complete (no API calls made).")
        return

    if not args.api_key:
        raise SystemExit("Missing API key. Set ELEVENLABS_API_KEY in dataset_generation/.env or pass --api-key.")
    if not args.voice_id:
        raise SystemExit("Missing Voice ID. Set ELEVENLABS_VOICE_ID in dataset_generation/.env or pass --voice-id.")

    wavs_dir = args.out / "wavs"
    raw_dir = args.out / "raw"
    transcripts_path = args.out / "transcripts.txt"
    wavs_dir.mkdir(parents=True, exist_ok=True)

    voice_settings: dict[str, float | bool] | None = None
    if not args.use_voice_defaults:
        voice_settings = {
            "stability": args.stability,
            "similarity_boost": args.similarity_boost,
            "style": args.style,
            "use_speaker_boost": True,
            "speed": args.speed,
        }

    session = requests.Session()
    generated = 0
    skipped = 0
    total_audio_sec = 0.0

    # Rebuild transcripts for all lines that exist on disk after each clip (safe if interrupted)
    def sync_transcripts() -> None:
        entries: list[tuple[str, str]] = []
        for num, line_text in enumerate(all_lines, start=1):
            fname = f"{num:04d}.wav"
            if (wavs_dir / fname).exists():
                entries.append((fname, line_text))
        write_transcripts(transcripts_path, entries)

    try:
        for pos, (line_num, text) in enumerate(indexed_lines, start=1):
            stem = f"{line_num:04d}"
            wav_path = wavs_dir / f"{stem}.wav"

            if wav_path.exists() and wav_path.stat().st_size > 0 and not args.overwrite:
                dur = sf.info(str(wav_path)).duration
                total_audio_sec += dur
                skipped += 1
                print(f"[{pos}/{len(indexed_lines)}] Skip existing {wav_path.name} ({dur:.2f}s)")
                continue

            print(f"[{pos}/{len(indexed_lines)}] Generating {wav_path.name}: {text[:70]}{'...' if len(text) > 70 else ''}")
            audio_bytes = synthesize_line(
                session=session,
                api_key=args.api_key,
                voice_id=args.voice_id,
                text=text,
                model_id=args.model_id,
                output_format=args.output_format,
                voice_settings=voice_settings,
            )

            if args.keep_raw:
                save_raw_audio(audio_bytes, args.output_format, raw_dir, stem)

            dur = audio_bytes_to_wav(audio_bytes, args.output_format, wav_path, target_sr=TARGET_SR)
            total_audio_sec += dur
            generated += 1
            sync_transcripts()
            print(f"  Saved {wav_path.name} ({dur:.2f}s @ {TARGET_SR}Hz mono)")

            if pos < len(indexed_lines) and args.delay > 0:
                time.sleep(args.delay)
    except KeyboardInterrupt:
        print("\nInterrupted by user. Progress saved — re-run the same command to resume.")
        sync_transcripts()
        sys.exit(130)
    finally:
        session.close()

    sync_transcripts()
    print("\n=== Summary ===")
    print(f"Generated   : {generated}")
    print(f"Skipped     : {skipped}")
    print(f"Total audio : {total_audio_sec / 60:.2f} minutes")
    print(f"WAVs folder : {wavs_dir.resolve()}")
    print(f"Transcripts : {transcripts_path.resolve()}")


if __name__ == "__main__":
    main()
