# Thanglish (English + Tamil) Voice Cloning & Training Pipeline

Built for high-quality Instagram Reel voiceovers in your own voice.

## Project Structure

```text
app.py                         # Voice Studio web UI (ElevenLabs, mic recording, cleaning, export, IndicF5 test)
data/
  recording_script.txt         # Line-by-line Thanglish training script
dataset_generation/
  generate_audio.py            # Standalone ElevenLabs batch TTS generator
  .env.example                 # Template for ElevenLabs credentials
notebooks/
  train_f5_colab.ipynb         # Google Colab T4 fine-tuning & inference notebook
scripts/
  prepare_audio.py             # Silence trim, denoise, resample to 24 kHz mono, loudness normalize
  record_dataset.py            # Interactive CLI mic recorder
  train_finetune.py            # CLI dataset builder (wavs/ + metadata.csv) for F5-TTS
  generate_voice.py            # Zero-shot IndicF5 reel voiceover generator (-16 LUFS, [pause Ns] tags)
docs/
  guide.html                   # Interactive step-by-step checklist
  skill.txt                    # Reel writing & delivery style guide
```

## 1. Install Dependencies (Python 3.10+)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install requests
```

> - If the IndicF5 download fails with a 401/gated error, accept the terms at https://huggingface.co/ai4bharat/IndicF5 and run `huggingface-cli login`.
> - **Important:** `ai4bharat/IndicF5` and upstream `SWivid/F5-TTS` both install under the `f5_tts` package name. Keep upstream `F5-TTS` in Google Colab (or in a separate local virtual environment such as `.venv_f5`).

## 2. Recommended Workflow: Voice Studio Web App (`app.py`)

Start the local studio and open **http://127.0.0.1:5000**:

```powershell
.\.venv\Scripts\Activate.ps1
python app.py
```

1. **Create clips (pick either option):**
   - **Option A — ElevenLabs Studio:** Copy `dataset_generation/.env.example` to `dataset_generation/.env` and set your credentials (or enter your API key and Voice ID in the UI). Test lines with **Convert & Play Preview**, then click **Generate Full Dataset with These Settings** to synthesize `data/recording_script.txt` into 24 kHz mono WAVs. *(Never commit `.env` or live API keys to Git.)*
   - **Option B — Record (Optional Mic):** Record clips directly in the browser and click **Save clip**.
2. **Clean clips:** Click **Clean all clips** to trim silence, denoise, and normalize audio to 24 kHz mono WAV.
3. **Export for Colab:** Click **Export dataset_f5.zip**. This validates every clip (**2.5–16s** duration, romanized Thanglish text with no Tamil Unicode script) and writes `webapp_data/dataset_f5.zip`.

## 3. Fine-Tune on Google Colab (T4 GPU)

1. Upload `webapp_data/dataset_f5.zip` to Google Drive at **`MyDrive/tts/dataset_f5.zip`** (or directly to `/content/`).
2. Open `notebooks/train_f5_colab.ipynb` in either:
   - **Google Colab Web:** `Runtime -> Change runtime type -> T4 GPU`
   - **VS Code Colab Extension:** `Select Kernel -> Select Another Kernel... -> Colab -> New Colab Server -> GPU -> T4`
3. Run the cells in order:
   - **Cells 1–4:** Verify GPU and mount Drive, install upstream `F5-TTS`, unzip and sanity-check clip durations, strip CRLF endings, and build the Arrow dataset.
   - **Cell 5 (Fine-tune):** Trains `F5TTS_v1_Base` with configurable top-level parameters (`RUN_NAME`, `EPOCHS`, `LEARNING_RATE`, `BATCH_SIZE_PER_GPU`, `SAVE_PER_UPDATES`), streams live logs, automatically syncs `model_last.pt` to `MyDrive/tts/ckpts/{RUN_NAME}/`, and automatically resumes on disconnect when `RESUME_FROM_DRIVE = True`.
   - **Cell 6 (Verify):** Compare **REAL** vs. **GENERATED** checkpoint audio samples.
   - **Cell 7 (Save bundle):** Saves a versioned, self-contained bundle (`model_last.pt`, `vocab.txt`, `ref.wav`, `ref.txt`) to `MyDrive/tts/models/{RUN_NAME}/`.
   - **Cell 8 (Generate):** Generates a Thanglish voiceover, saves timestamped WAVs to `MyDrive/tts/outputs/`, and optionally downloads them.

> **Inference-only reuse:** Once your model bundle is saved to Google Drive (Cell 7), a fresh Colab T4 session only needs **Cells 1, 2, and 8** to generate new voiceovers.

## 4. Running Your Trained Model Locally (Optional)

Because `IndicF5` (in `.venv`) and upstream `F5-TTS` share the `f5_tts` package name, install upstream `f5-tts` with a CUDA-enabled PyTorch build in a **separate** virtual environment (e.g., `.venv_f5`):

```powershell
python -m venv .venv_f5
.\.venv_f5\Scripts\Activate.ps1
# Install CUDA PyTorch matching your NVIDIA driver, then:
pip install f5-tts
```

Download your Drive bundle (`model_last.pt`, `vocab.txt`, `ref.wav`, `ref.txt`) to a local folder outside Git tracking (add `models/` and `*.pt` to `.gitignore` if storing inside the repo) and run `f5-tts_infer-cli`:

```powershell
f5-tts_infer-cli --model F5TTS_v1_Base `
  --ckpt_file models\my_voice_v1\model_last.pt `
  --vocab_file models\my_voice_v1\vocab.txt `
  --ref_audio models\my_voice_v1\ref.wav `
  --ref_text "<exact text from ref.txt>" `
  --gen_text "Indha photo-va paaru..." `
  --output_dir out --output_file reel_voice.wav
```

## 5. CLI Alternatives & Zero-Shot IndicF5 Test

- **Standalone ElevenLabs CLI** (`dataset_generation/generate_audio.py`):
  ```powershell
  python dataset_generation/generate_audio.py --dry-run
  python dataset_generation/generate_audio.py
  ```
- **Standalone Mic Recording & Dataset Prep** (`scripts/record_dataset.py` + `scripts/train_finetune.py`, validates **2.5–16s** clips):
  ```powershell
  python scripts/record_dataset.py --list-devices
  python scripts/record_dataset.py --device <mic_index>
  python scripts/train_finetune.py --raw-wavs raw_dataset/raw_wavs --transcripts raw_dataset/transcripts.txt --out dataset_f5
  ```
- **Quick Zero-Shot IndicF5 Test (8–12s reference clip, Tamil script for Tamil words + English for English words):**
  ```powershell
  python scripts/prepare_audio.py raw_ref.wav clean_ref.wav
  python scripts/generate_voice.py `
    --ref-audio clean_ref.wav `
    --ref-text "வணக்கம், இந்த photo-வ நான் early morning-ல Ooty-ல எடுத்தேன்." `
    --text "இந்த photo-வ பாரு. [pause 0.4s] காலைல அஞ்சு மணிக்கு fog ரொம்ப thick-ஆ இருந்தது." `
    --out out/reel_voice.wav
  ```
