"""
Dataset builder & validator for fine-tuning F5-TTS on your own Thanglish voice.

Use this when you have recorded 20-45 minutes of your voice (150-350 short clips, 4-12s each)
and want the model to learn:
- Your exact calm storytelling cadence & tone
- Romanized Thanglish (e.g. "romba super paaru"); the F5-TTS base vocab has no Tamil script

Expected input:
  raw_dataset/
    transcripts.txt   (one line per clip: filename.wav|Your exact transcript here)
    raw_wavs/
      0001.wav
      0002.wav
      ...

Output (ready for F5-TTS fine-tuning on Colab / Kaggle GPU):
  dataset_f5/
    metadata.csv      (audio_file|text)
    wavs/
      0001.wav        (cleaned 24kHz mono WAV)
      ...
"""

from __future__ import annotations

import argparse
import csv
import re
import shlex
from pathlib import Path

from prepare_audio import clean_audio_file


MIN_DURATION_SEC = 2.5
MAX_DURATION_SEC = 15.0
TAMIL_SCRIPT_RE = re.compile(r"[\u0B80-\u0BFF]")


def build_f5_dataset(
    raw_wavs_dir: Path,
    transcripts_file: Path,
    output_dir: Path,
    denoise: bool = True,
) -> None:
    wavs_out = output_dir / "wavs"
    wavs_out.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / "metadata.csv"

    rows: list[tuple[str, str, float]] = []
    skipped = 0
    total_sec = 0.0

    lines = transcripts_file.read_text(encoding="utf-8").splitlines()
    for line_no, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "|" not in line:
            print(f"[Line {line_no}] Skipped (missing '|'): {line}")
            skipped += 1
            continue

        filename, transcript = [part.strip() for part in line.split("|", 1)]
        src_audio = raw_wavs_dir / filename
        if not src_audio.exists():
            print(f"[Line {line_no}] Missing audio file: {src_audio}")
            skipped += 1
            continue
        if not transcript:
            print(f"[Line {line_no}] Empty transcript for {filename}")
            skipped += 1
            continue
        if TAMIL_SCRIPT_RE.search(transcript):
            print(f"[Line {line_no}] Skipped {filename}: Tamil script found, write it in romanized Thanglish")
            skipped += 1
            continue

        dst_name = f"{src_audio.stem}.wav"
        dst_audio = wavs_out / dst_name
        dur = clean_audio_file(src_audio, dst_audio, denoise=denoise, trim_silence=True)

        if dur < MIN_DURATION_SEC or dur > MAX_DURATION_SEC:
            print(
                f"[Line {line_no}] Skipped {filename}: duration {dur:.2f}s "
                f"(must be {MIN_DURATION_SEC}-{MAX_DURATION_SEC}s for stable training)"
            )
            dst_audio.unlink(missing_ok=True)
            skipped += 1
            continue

        rows.append((f"wavs/{dst_name}", transcript, dur))
        total_sec += dur

    with metadata_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="|")
        writer.writerow(["audio_file", "text"])
        writer.writerows(row[:2] for row in rows)

    print("\n=== Dataset Summary ===")
    print(f"Valid clips : {len(rows)}")
    print(f"Skipped     : {skipped}")
    print(f"Total audio : {total_sec / 60:.2f} minutes")
    print(f"Saved to    : {output_dir.resolve()}")

    if total_sec < 15 * 60:
        print("Quality tip : Aim for 20-45 minutes of varied sentences for best fine-tuning quality.")
    if not rows:
        return

    name = output_dir.name
    remote = f"/content/{name}"
    repo = "/content/F5-TTS"
    # F5-TTS clips reference audio to 12s, so pick the clip nearest 10s within that limit.
    ref_path, ref_text, _ = min(rows, key=lambda r: abs(r[2] - 10.0) if r[2] <= 12.0 else float("inf"))

    print("\n=== Next Steps in a fresh Google Colab T4 runtime (prefix commands with ! in a cell) ===")
    print("1. Install F5-TTS from source (fine-tuning needs the repo's data/ and ckpts/ folders):")
    print(f"   git clone https://github.com/SWivid/F5-TTS.git {repo}")
    print(f"   pip install -e {repo}")
    print(f"2. Zip '{name}', upload the zip to /content, then: unzip -q /content/{name}.zip -d /content")
    print("3. Make audio paths absolute (F5-TTS requires it) and build the Arrow dataset:")
    print(f"   sed -i 's#^wavs/#{remote}/wavs/#' {remote}/metadata.csv")
    print(f"   python {repo}/src/f5_tts/train/datasets/prepare_csv_wavs.py {remote}/metadata.csv {repo}/data/{name}_char")
    print("4. Fine-tune (warmup kept small: the 20000 default exceeds this run's total updates and under-trains):")
    print(
        f"   accelerate launch --mixed_precision=fp16 {repo}/src/f5_tts/train/finetune_cli.py \\\n"
        "     --exp_name F5TTS_v1_Base \\\n"
        f"     --dataset_name {name} \\\n"
        "     --tokenizer char \\\n"
        "     --finetune \\\n"
        "     --learning_rate 1e-5 \\\n"
        "     --batch_size_per_gpu 3200 \\\n"
        "     --batch_size_type frame \\\n"
        "     --max_samples 64 \\\n"
        "     --epochs 80 \\\n"
        "     --num_warmup_updates 100 \\\n"
        "     --save_per_updates 500 \\\n"
        "     --keep_last_n_checkpoints 3 \\\n"
        "     --log_samples"
    )
    print(f"5. Listen to {repo}/ckpts/{name}/samples/update_*_gen.wav next to *_ref.wav (your real voice).")
    print("6. Generate new lines in your fine-tuned voice:")
    print(
        "   f5-tts_infer-cli --model F5TTS_v1_Base \\\n"
        f"     --ckpt_file {repo}/ckpts/{name}/model_last.pt \\\n"
        f"     --vocab_file {repo}/data/{name}_char/vocab.txt \\\n"
        f"     --ref_audio {remote}/{ref_path} \\\n"
        f"     --ref_text {shlex.quote(ref_text)} \\\n"
        "     --gen_text 'Indha photo-va paaru, light romba soft-aa irundhadhu.' \\\n"
        "     --output_dir /content/out --output_file reel_voice.wav"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & validate F5-TTS fine-tuning dataset.")
    parser.add_argument("--raw-wavs", type=Path, required=True, help="Folder with your recorded clips.")
    parser.add_argument(
        "--transcripts",
        type=Path,
        required=True,
        help="UTF-8 file with 'filename.wav|transcript' per line.",
    )
    parser.add_argument("--out", type=Path, default=Path("dataset_f5"), help="Output dataset folder.")
    parser.add_argument("--no-denoise", action="store_true", help="Disable noise reduction.")
    args = parser.parse_args()

    build_f5_dataset(
        raw_wavs_dir=args.raw_wavs,
        transcripts_file=args.transcripts,
        output_dir=args.out,
        denoise=not args.no_denoise,
    )


if __name__ == "__main__":
    main()
