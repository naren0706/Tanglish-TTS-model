"""Flask web app: record voice in the browser, enter what you said, clean it, generate voiceover.

Run:  pip install flask   (plus requirements.txt)
      python app.py       then open http://127.0.0.1:5000
"""
from __future__ import annotations

import os
import re
import shutil
import sys
import threading
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request, send_from_directory

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE / "scripts"))  # lets us import prepare_audio / generate_voice
sys.path.insert(0, str(BASE / "dataset_generation"))  # lets us import generate_audio helpers
DATA = BASE / "webapp_data"
RAW, CLEAN, OUT = DATA / "raw", DATA / "clean", DATA / "out"
TRANSCRIPTS = DATA / "transcripts.txt"
for d in (RAW, CLEAN, OUT):
    d.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
lock = threading.Lock()
job = {"state": "idle", "message": "", "file": None}
el_job = {"state": "idle", "message": "", "done": 0, "total": 0, "skipped": 0}


def _load_el_env() -> None:
    from generate_audio import load_dotenv

    load_dotenv(BASE / "dataset_generation" / ".env")
    load_dotenv(BASE / ".env")


_load_el_env()


# ---------- helpers ----------
def read_transcripts() -> dict[str, str]:
    data: dict[str, str] = {}
    if TRANSCRIPTS.exists():
        for line in TRANSCRIPTS.read_text(encoding="utf-8").splitlines():
            if "|" in line:
                k, v = line.split("|", 1)
                data[k.strip()] = v.strip()
    return data


def write_transcripts(data: dict[str, str]) -> None:
    TRANSCRIPTS.write_text("".join(f"{k}|{v}\n" for k, v in sorted(data.items())), encoding="utf-8")


def safe_name(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9_-]", "", Path(name).stem)
    if not stem:
        raise ValueError("Invalid clip name")
    return stem + ".wav"


def next_name() -> str:
    nums = [int(p.stem) for p in RAW.glob("*.wav") if p.stem.isdigit()]
    return f"{(max(nums) + 1) if nums else 1:04d}.wav"


# ---------- pages ----------
@app.get("/")
def index():
    return render_template("index.html")


# ---------- API ----------
@app.get("/api/script")
def api_script():
    p = BASE / "data" / "recording_script.txt"
    lines = []
    if p.exists():
        lines = [l.strip() for l in p.read_text(encoding="utf-8").splitlines()
                 if l.strip() and not l.strip().startswith("#")]
    return jsonify(lines)


@app.get("/api/clips")
def api_clips():
    tr = read_transcripts()
    clips = []
    for p in sorted(RAW.glob("*.wav")):
        clips.append({"name": p.name, "text": tr.get(p.name, ""), "clean": (CLEAN / p.name).exists()})
    return jsonify(clips)


@app.post("/api/upload")
def api_upload():
    f = request.files.get("audio")
    text = " ".join(request.form.get("text", "").split()).replace("|", " ").strip()
    if not f:
        return jsonify(error="No audio received"), 400
    if not text:
        return jsonify(error="Please type what you said"), 400
    try:
        name = safe_name(request.form["name"]) if request.form.get("name") else next_name()
    except ValueError as e:
        return jsonify(error=str(e)), 400
    f.save(RAW / name)
    (CLEAN / name).unlink(missing_ok=True)  # old cleaned version is stale
    with lock:
        tr = read_transcripts()
        tr[name] = text
        write_transcripts(tr)
    return jsonify(name=name)


@app.post("/api/text/<name>")
def api_text(name):
    name = safe_name(name)
    text = " ".join((request.json or {}).get("text", "").split()).replace("|", " ").strip()
    with lock:
        tr = read_transcripts()
        tr[name] = text
        write_transcripts(tr)
    return jsonify(ok=True)


@app.delete("/api/clips/<name>")
def api_delete(name):
    name = safe_name(name)
    (RAW / name).unlink(missing_ok=True)
    (CLEAN / name).unlink(missing_ok=True)
    with lock:
        tr = read_transcripts()
        tr.pop(name, None)
        write_transcripts(tr)
    return jsonify(ok=True)


@app.delete("/api/data")
def api_delete_all():
    if job["state"] == "running" or el_job["state"] == "running":
        return jsonify(error="A generation is currently running"), 409
    deleted = 0
    with lock:
        for folder in (RAW, CLEAN, OUT):
            for p in folder.glob("*.wav"):
                p.unlink(missing_ok=True)
                deleted += 1
        (DATA / "dataset_f5.zip").unlink(missing_ok=True)
        TRANSCRIPTS.unlink(missing_ok=True)
    return jsonify(ok=True, deleted=deleted)


@app.post("/api/clean")
def api_clean():
    from prepare_audio import clean_audio_file

    body = request.json or {}
    only = body.get("name")
    denoise = bool(body.get("denoise", True))
    files = [RAW / safe_name(only)] if only else sorted(RAW.glob("*.wav"))
    results, errors = [], []
    for p in files:
        try:
            dur = clean_audio_file(p, CLEAN / p.name, denoise=denoise, trim_silence=True)
            results.append({"name": p.name, "duration": round(dur, 2)})
        except Exception as e:  # report per-file problems, keep going
            errors.append(f"{p.name}: {e}")
    return jsonify(cleaned=results, errors=errors)


@app.post("/api/export")
def api_export():
    """Zip cleaned clips as dataset_f5.zip (wavs/ + metadata.csv) for notebooks/train_f5_colab.ipynb."""
    import csv
    import io
    import zipfile

    import soundfile as sf

    tr = read_transcripts()
    rows, skipped = [], []
    for p in sorted(CLEAN.glob("*.wav")):
        text = tr.get(p.name, "")
        dur = sf.info(str(p)).duration
        if not text:
            skipped.append(f"{p.name}: no transcript")
        elif re.search(r"[\u0B80-\u0BFF]", text):
            skipped.append(f"{p.name}: Tamil script (use romanized Thanglish)")
        elif not 2.5 <= dur <= 16.0:
            skipped.append(f"{p.name}: {dur:.1f}s (needs 2.5-16s)")
        else:
            rows.append((p, text, dur))
    if not rows:
        return jsonify(error="No valid cleaned clips to export", skipped=skipped), 400

    buf = io.StringIO()
    w = csv.writer(buf, delimiter="|", lineterminator="\n")
    w.writerow(["audio_file", "text"])
    w.writerows((f"wavs/{p.name}", t) for p, t, _ in rows)
    zpath = DATA / "dataset_f5.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("dataset_f5/metadata.csv", buf.getvalue())
        for p, _, _ in rows:
            z.write(p, f"dataset_f5/wavs/{p.name}")
    minutes = sum(d for _, _, d in rows) / 60
    return jsonify(clips=len(rows), minutes=round(minutes, 1), skipped=skipped, url="/files/export/dataset_f5.zip")


@app.post("/api/generate")
def api_generate():
    body = request.json or {}
    ref = body.get("ref")
    script = (body.get("text") or "").strip()
    if not ref or not script:
        return jsonify(error="Choose a reference clip and enter script text"), 400
    ref_path = CLEAN / safe_name(ref)
    ref_text = read_transcripts().get(ref_path.name, "")
    if not ref_path.exists():
        return jsonify(error="Clean that clip first"), 400
    if not ref_text:
        return jsonify(error="Reference clip has no transcript"), 400
    if job["state"] == "running":
        return jsonify(error="A generation is already running"), 409

    out_name = f"voiceover_{len(list(OUT.glob('*.wav'))) + 1:03d}.wav"

    def run():
        job.update(state="running", message="Loading model (first time downloads it)...", file=None)
        try:
            from generate_voice import generate_voiceover

            generate_voiceover(script, ref_path, ref_text, OUT / out_name)
            job.update(state="done", message="Finished", file=out_name)
        except Exception as e:
            job.update(state="error", message=str(e), file=None)

    threading.Thread(target=run, daemon=True).start()
    return jsonify(ok=True)


@app.get("/api/status")
def api_status():
    return jsonify(job)


# ---------- ElevenLabs API ----------
def _resolve_el_params(body: dict) -> tuple[str, str, str, str, dict | None]:
    _load_el_env()
    api_key = (body.get("api_key") or os.environ.get("ELEVENLABS_API_KEY") or "").strip()
    voice_id = (body.get("voice_id") or os.environ.get("ELEVENLABS_VOICE_ID") or "").strip()
    model_id = (body.get("model_id") or os.environ.get("ELEVENLABS_MODEL_ID") or "eleven_v4").strip()
    output_format = (body.get("output_format") or "mp3_44100_128").strip()
    voice_settings = body.get("voice_settings")
    if not isinstance(voice_settings, dict):
        voice_settings = None
    return api_key, voice_id, model_id, output_format, voice_settings


def _read_script_lines() -> list[str]:
    p = BASE / "data" / "recording_script.txt"
    if not p.exists():
        return []
    return [
        l.strip()
        for l in p.read_text(encoding="utf-8").splitlines()
        if l.strip() and not l.strip().startswith("#")
    ]


@app.get("/api/elevenlabs/config")
def api_el_config():
    _load_el_env()
    api_key = os.environ.get("ELEVENLABS_API_KEY", "").strip()
    hint = f"{api_key[:5]}...{api_key[-4:]}" if len(api_key) > 10 else ("(set)" if api_key else "")
    lines = _read_script_lines()
    return jsonify(
        has_api_key=bool(api_key),
        api_key_hint=hint,
        voice_id=os.environ.get("ELEVENLABS_VOICE_ID", "").strip(),
        model_id=os.environ.get("ELEVENLABS_MODEL_ID", "eleven_v4").strip(),
        script_lines=len(lines),
        script_chars=sum(len(l) for l in lines),
    )


@app.post("/api/elevenlabs/preview")
def api_el_preview():
    import requests
    from generate_audio import synthesize_line

    body = request.json or {}
    text = (body.get("text") or "").strip()
    api_key, voice_id, model_id, output_format, voice_settings = _resolve_el_params(body)
    if not text:
        return jsonify(error="Select or enter text to preview"), 400
    if not api_key:
        return jsonify(error="Missing ElevenLabs API key (set in UI or dataset_generation/.env)"), 400
    if not voice_id:
        return jsonify(error="Missing ElevenLabs Voice ID"), 400

    try:
        audio_bytes = synthesize_line(
            requests.Session(),
            api_key=api_key,
            voice_id=voice_id,
            text=text,
            model_id=model_id,
            output_format=output_format,
            voice_settings=voice_settings,
        )
    except Exception as exc:
        return jsonify(error=str(exc)), 502

    mime = "audio/mpeg" if output_format.startswith("mp3_") else "application/octet-stream"
    return Response(audio_bytes, mimetype=mime)


@app.post("/api/elevenlabs/batch")
def api_el_batch():
    if el_job["state"] == "running":
        return jsonify(error="ElevenLabs batch generation is already running"), 409

    body = request.json or {}
    api_key, voice_id, model_id, output_format, voice_settings = _resolve_el_params(body)
    overwrite = bool(body.get("overwrite", False))
    lines = _read_script_lines()
    if not lines:
        return jsonify(error="No lines found in data/recording_script.txt"), 400
    if not api_key:
        return jsonify(error="Missing ElevenLabs API key (set in UI or dataset_generation/.env)"), 400
    if not voice_id:
        return jsonify(error="Missing ElevenLabs Voice ID"), 400

    def run():
        import requests
        from generate_audio import audio_bytes_to_wav, synthesize_line

        total = len(lines)
        el_job.update(state="running", message=f"Starting 0/{total}...", done=0, total=total, skipped=0)
        session = requests.Session()
        try:
            with lock:
                tr = read_transcripts()
            text_to_clip = {v: k for k, v in tr.items()}

            for idx, raw_line in enumerate(lines, start=1):
                clean_text = " ".join(raw_line.split()).replace("|", " ").strip()
                if not clean_text:
                    continue

                if not overwrite and clean_text in text_to_clip:
                    el_job["skipped"] += 1
                    el_job["message"] = f"Line {idx}/{total} skipped (already in dataset)"
                    continue

                el_job["message"] = f"Generating {idx}/{total}: {clean_text[:45]}..."
                audio_bytes = synthesize_line(
                    session,
                    api_key=api_key,
                    voice_id=voice_id,
                    text=raw_line,
                    model_id=model_id,
                    output_format=output_format,
                    voice_settings=voice_settings,
                )

                with lock:
                    tr = read_transcripts()
                    existing_map = {v: k for k, v in tr.items()}
                    clip_name = existing_map.get(clean_text) if overwrite else None
                    if not clip_name:
                        clip_name = next_name()
                    clean_path = CLEAN / clip_name
                    audio_bytes_to_wav(audio_bytes, output_format, clean_path, target_sr=24000)
                    shutil.copy2(clean_path, RAW / clip_name)
                    tr[clip_name] = clean_text
                    write_transcripts(tr)

                el_job["done"] += 1

            el_job.update(
                state="done",
                message=f"Updated dataset: {el_job['done']} generated, {el_job['skipped']} skipped.",
            )
        except Exception as exc:
            el_job.update(state="error", message=str(exc))

    threading.Thread(target=run, daemon=True).start()
    return jsonify(ok=True, total=len(lines))


@app.get("/api/elevenlabs/status")
def api_el_status():
    return jsonify(el_job)


@app.get("/files/<kind>/<name>")
def files(kind, name):
    folder = {"raw": RAW, "clean": CLEAN, "out": OUT, "export": DATA}.get(kind)
    if folder is None:
        return "Not found", 404
    return send_from_directory(folder, name)


if __name__ == "__main__":
    # Preload heavy audio dependencies in the background so the first Clean click is fast
    def _preload_audio():
        try:
            import prepare_audio  # noqa: F401
        except Exception:
            pass

    threading.Thread(target=_preload_audio, daemon=True).start()
    # localhost is treated as a secure origin, so the mic works without HTTPS
    app.run(host="127.0.0.1", port=5000, debug=False)
