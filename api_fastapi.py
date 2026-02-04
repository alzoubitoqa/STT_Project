import numpy as np
import torch
import librosa
import tempfile
from pathlib import Path
from fastapi import FastAPI, UploadFile, File
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC

app = FastAPI(title="Arabic STT API")

PROJECT = Path(__file__).resolve().parent
MODEL_DIR = PROJECT / "wav2vec2-finetuned"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

processor = None
model = None

@app.on_event("startup")
def load_on_startup():
    global processor, model
    if not MODEL_DIR.exists():
        raise RuntimeError("Model folder not found: wav2vec2-finetuned. Train first.")
    processor = Wav2Vec2Processor.from_pretrained(str(MODEL_DIR))
    model = Wav2Vec2ForCTC.from_pretrained(str(MODEL_DIR)).to(device)
    model.eval()
    print("Loaded model on:", device)

def transcribe_file(path: str) -> str:
    audio, _ = librosa.load(path, sr=16000, mono=True)
    audio = np.asarray(audio, dtype=np.float32)

    inputs = processor(audio, sampling_rate=16000, return_tensors="pt", padding=True)
    input_values = inputs.input_values.to(device)

    with torch.no_grad():
        logits = model(input_values).logits

    pred_ids = torch.argmax(logits, dim=-1)
    return processor.batch_decode(pred_ids)[0]

@app.get("/health")
def health():
    return {"status": "ok", "device": str(device)}

@app.post("/transcribe")
async def transcribe(audio: UploadFile = File(...)):
    # save upload to temp file
    suffix = "." + (audio.filename.split(".")[-1] if audio.filename and "." in audio.filename else "wav")
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await audio.read()
        tmp.write(content)
        tmp_path = tmp.name

    text = transcribe_file(tmp_path)
    return {"filename": audio.filename, "text": text}
