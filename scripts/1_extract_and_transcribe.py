import os
import json
import zipfile
from pathlib import Path
from pydub import AudioSegment
import torch
import whisper

PROJECT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT / "data"
WORK_DIR = PROJECT / "work"
MP3_DIR = WORK_DIR / "mp3"
WAV_DIR = WORK_DIR / "wav"
TRANSCRIPTS_PATH = WORK_DIR / "transcripts.json"

ZIP_PATH = DATA_DIR / "common_voice_ar.zip"

def extract_zip(zip_path: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(out_dir)

def mp3_to_wav_16k_mono(mp3_path: Path, wav_path: Path):
    audio = AudioSegment.from_file(mp3_path)
    audio = audio.set_frame_rate(16000).set_channels(1)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    audio.export(wav_path, format="wav")

def main():
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    MP3_DIR.mkdir(parents=True, exist_ok=True)
    WAV_DIR.mkdir(parents=True, exist_ok=True)

    # ---- GPU detection ----
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device for Whisper:", device)
    if device == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    print(f"[1] Extracting: {ZIP_PATH}")
    extract_zip(ZIP_PATH, MP3_DIR)

    print("[2] Loading Whisper model...")
    # base/small are OK; small is usually better but slower
    model = whisper.load_model("base", device=device)

    transcripts = {}

    mp3_files = sorted([p for p in MP3_DIR.glob("**/*.mp3")])
    print(f"[3] Found {len(mp3_files)} mp3 files")

    for i, mp3_file in enumerate(mp3_files, start=1):
        wav_file = WAV_DIR / (mp3_file.stem + ".wav")
        mp3_to_wav_16k_mono(mp3_file, wav_file)

        # fp16 only works on GPU
        result = model.transcribe(
            str(wav_file),
            fp16=(device == "cuda")
        )
        text = (result.get("text") or "").strip()

        transcripts[mp3_file.stem] = {
            "wav": str(wav_file),
            "text": text
        }

        if i % 10 == 0 or i == len(mp3_files):
            print(f"  processed {i}/{len(mp3_files)}")

    with open(TRANSCRIPTS_PATH, "w", encoding="utf-8") as f:
        json.dump(transcripts, f, ensure_ascii=False, indent=2)

    print(f"[DONE] Saved transcripts to: {TRANSCRIPTS_PATH}")

if __name__ == "__main__":
    main()
