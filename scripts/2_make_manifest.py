import json
import pandas as pd
import librosa
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
WORK_DIR = PROJECT / "work"
TRANSCRIPTS_PATH = WORK_DIR / "transcripts.json"
MANIFEST_PATH = WORK_DIR / "audio_manifest.csv"

def main():
    with open(TRANSCRIPTS_PATH, "r", encoding="utf-8") as f:
        transcripts = json.load(f)

    rows = []
    for k, v in transcripts.items():
        wav_path = v["wav"]
        text = (v["text"] or "").strip()
        if not text:
            continue

        duration = librosa.get_duration(path=wav_path)
        rows.append({"file": wav_path, "text": text, "duration": duration})

    df = pd.DataFrame(rows)
    df.to_csv(MANIFEST_PATH, index=False, encoding="utf-8")
    print(f"[DONE] Manifest saved: {MANIFEST_PATH}")
    print(df.head())

if __name__ == "__main__":
    main()
