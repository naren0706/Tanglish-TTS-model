# Thanglish (English + Tamil) Voice Cloning & Training Pipeline

Built for high-quality Instagram Reel voiceovers in your own voice.

## 1. Install dependencies (Python 3.10+)

```bash
pip install -r requirements.txt
```

> Use **Google Colab** or **Kaggle** (free T4/P100 GPU) for fast generation and fine-tuning.
> If the IndicF5 download fails with a 401/gated error, accept the terms at https://huggingface.co/ai4bharat/IndicF5 and run `huggingface-cli login`.

## 2. Quickest High-Quality Test (IndicF5 Zero-Shot, 10s of your voice)

1. Record **8–12 seconds** of your voice in a quiet room, calm storytelling tone, no music/echo.
2. Clean the reference audio to 24 kHz mono WAV:

```bash
python scripts/prepare_audio.py raw_ref.wav clean_ref.wav
```

3. Generate a reel voiceover (use Tamil script for Tamil words + English for English words for crispest IndicF5 pronunciation):

```bash
python scripts/generate_voice.py \
  --ref-audio clean_ref.wav \
  --ref-text "வணக்கம், இந்த photo-வ நான் early morning-ல Ooty-ல எடுத்தேன்." \
  --text "இந்த photo-வ பாரு. [pause 0.4s] காலைல அஞ்சு மணிக்கு fog ரொம்ப thick-ஆ இருந்தது. ஆனா ஒரு minute-ல light change ஆகி, whole frame magic மாதிரி மாறிடுச்சு. Save this for your next trip." \
  --out out/reel_voice.wav
```

## 3. Custom Fine-Tuning (Pure Thanglish + Your Exact Voice)

When you want to train directly on **romanized Thanglish** (`Indha photo-va paaru, light romba super-aa irundhadhu`):

1. Record **150–300 short clips** (4–12 seconds each, 20–45 minutes total) in the same mic/room/tone.
2. Create `transcripts.txt` with one line per clip (romanized only; Tamil-script lines are skipped because the F5-TTS base vocabulary has no Tamil letters):
   ```text
   0001.wav|Indha photo-va naan early morning-la Ooty-la eduthen.
   0002.wav|Light romba fast-aa change aachu, aana wait pannadhukku worth.
   ```
3. Build and validate the cleaned dataset:
   ```bash
   python scripts/train_finetune.py --raw-wavs raw_wavs --transcripts transcripts.txt --out dataset_f5
   ```
4. In a **fresh** Google Colab T4 runtime (IndicF5 and F5-TTS both install a package named `f5_tts`), run the steps printed by the script: install F5-TTS from source, fine-tune, compare checkpoint samples with your real recordings, then generate with your fine-tuned voice.
