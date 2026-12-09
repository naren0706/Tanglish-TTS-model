"""
Interactive studio recorder for building your F5-TTS voice training dataset.

Shows one sentence at a time from recording_script.txt, records from your mic at
48 kHz mono WAV, checks duration & volume levels, and writes:
  raw_dataset/
    raw_wavs/0001.wav ...
    transcripts.txt   (filename.wav|transcript)

Automatically resumes from the last completed sentence if you stop and continue later.

Install recording dependency once:
  pip install sounddevice soundfile numpy
"""

from __future__ import annotations

import argparse
import queue
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

try:
    import sounddevice as sd
except ImportError as exc:
    raise SystemExit(
        "Missing 'sounddevice'. Install it first:\n  pip install sounddevice"
    ) from exc


RECORD_SR = 48000
MIN_SEC = 3.0
MAX_SEC = 14.0


def load_script(script_path: Path) -> list[str]:
    lines = []
    for raw in script_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            lines.append(line)
    return lines


def load_completed(transcripts_path: Path) -> dict[int, str]:
    completed: dict[int, str] = {}
    if not transcripts_path.exists():
        return completed
    for raw in transcripts_path.read_text(encoding="utf-8").splitlines():
        if "|" not in raw:
            continue
        fname, text = raw.split("|", 1)
        stem = Path(fname.strip()).stem
        if stem.isdigit():
            completed[int(stem)] = text.strip()
    return completed


def save_transcripts(transcripts_path: Path, completed: dict[int, str]) -> None:
    lines = [f"{idx:04d}.wav|{text}" for idx, text in sorted(completed.items())]
    transcripts_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def record_take(device: int | None) -> np.ndarray:
    audio_q: queue.Queue[np.ndarray] = queue.Queue()

    def callback(indata, frames, time_info, status):
        if status:
            print(f"  [mic warning: {status}]", file=sys.stderr)
        audio_q.put(indata.copy())

    with sd.InputStream(samplerate=RECORD_SR, channels=1, dtype="float32", device=device, callback=callback):
        input("  >>> RECORDING... speak calmly, then press [Enter] to stop: ")

    chunks = []
    while not audio_q.empty():
        chunks.append(audio_q.get())
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks, axis=0).squeeze(-1)


def print_level_check(audio: np.ndarray) -> float:
    dur = len(audio) / RECORD_SR
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    peak_db = 20.0 * np.log10(max(peak, 1e-6))
    notes = []
    if dur < MIN_SEC:
        notes.append(f"TOO SHORT (<{MIN_SEC:.0f}s)")
    elif dur > MAX_SEC:
        notes.append(f"TOO LONG (>{MAX_SEC:.0f}s)")
    if peak > 0.98:
        notes.append("CLIPPED - step back or lower mic gain")
    elif peak < 0.05:
        notes.append("VERY QUIET - move closer or raise mic gain")
    status = " | ".join(notes) if notes else "GOOD"
    print(f"  Recorded {dur:.2f}s | Peak {peak_db:.1f} dB | {status}")
    return dur


def main() -> None:
    parser = argparse.ArgumentParser(description="Record voice training clips one sentence at a time.")
    parser.add_argument("--script", type=Path, default=Path("data/recording_script.txt"), help="Text file of sentences.")
    parser.add_argument("--out", type=Path, default=Path("raw_dataset"), help="Output folder for raw_wavs & transcripts.")
    parser.add_argument("--device", type=int, default=None, help="Input device index (see --list-devices).")
    parser.add_argument("--list-devices", action="store_true", help="List available microphones and exit.")
    args = parser.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return

    sentences = load_script(args.script)
    if not sentences:
        raise SystemExit(f"No sentences found in {args.script}")

    wavs_dir = args.out / "raw_wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)
    transcripts_path = args.out / "transcripts.txt"
    completed = load_completed(transcripts_path)

    print(f"Loaded {len(sentences)} sentences | Already recorded: {len(completed)}")
    print("Tip: Keep the same room, mic distance (~15 cm), and calm storytelling voice.\n")

    for idx, text in enumerate(sentences, start=1):
        wav_path = wavs_dir / f"{idx:04d}.wav"
        if idx in completed and wav_path.exists():
            continue

        while True:
            print("=" * 72)
            print(f"[{idx}/{len(sentences)}] Read calmly:")
            print(f"\n  {text}\n")
            cmd = input("Press [Enter] to start recording, [s] to skip, [q] to quit: ").strip().lower()
            if cmd == "q":
                print(f"\nSaved progress ({len(completed)} clips) to {args.out.resolve()}")
                return
            if cmd == "s":
                break

            audio = record_take(args.device)
            print_level_check(audio)

            while True:
                action = input("  [Enter]=Keep & next | [p]=Play back | [r]=Re-record | [q]=Quit: ").strip().lower()
                if action == "p":
                    sd.play(audio, RECORD_SR)
                    sd.wait()
                elif action == "r":
                    break
                elif action == "q":
                    print(f"\nSaved progress ({len(completed)} clips) to {args.out.resolve()}")
                    return
                else:
                    sf.write(str(wav_path), audio, RECORD_SR, subtype="PCM_16")
                    completed[idx] = text
                    save_transcripts(transcripts_path, completed)
                    print(f"  Saved {wav_path.name}")
                    break

            if action != "r":
                break

    print(f"\nAll done! {len(completed)} clips saved in {args.out.resolve()}")
    print("Next step: clean & package dataset for Colab:")
    print(f"  python scripts/train_finetune.py --raw-wavs {wavs_dir} --transcripts {transcripts_path} --out dataset_f5")


if __name__ == "__main__":
    main()
