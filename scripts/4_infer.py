import torch
import librosa
from pathlib import Path
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

PROJECT = Path(__file__).resolve().parents[1]
LOCAL_MODEL_DIR = PROJECT / "wav2vec2-finetuned"

# fallback (only used if local model folder is missing)
FALLBACK_MODEL_NAME = "jonatasgrosman/wav2vec2-large-xlsr-53-arabic"

def transcribe(file_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Inference device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    if LOCAL_MODEL_DIR.exists() and any(LOCAL_MODEL_DIR.iterdir()):
        model_source = str(LOCAL_MODEL_DIR)
        print("Loading LOCAL model from:", model_source)
    else:
        model_source = FALLBACK_MODEL_NAME
        print("Local model not found. Loading HUB model:", model_source)

    processor = Wav2Vec2Processor.from_pretrained(model_source)
    model = Wav2Vec2ForCTC.from_pretrained(model_source).to(device)
    model.eval()

    audio, _ = librosa.load(file_path, sr=16000)
    inputs = processor(audio, sampling_rate=16000, return_tensors="pt", padding=True)

    with torch.no_grad():
        logits = model(inputs.input_values.to(device)).logits

    pred_ids = torch.argmax(logits, dim=-1)
    return processor.batch_decode(pred_ids)[0]

if __name__ == "__main__":
    wav_dir = PROJECT / "work" / "wav"
    wav_files = list(wav_dir.glob("*.wav"))
    if not wav_files:
        raise FileNotFoundError("No wav files in work/wav. Run scripts/1_extract_and_transcribe.py first.")

    test_wav = str(wav_files[0])
    print("Test file:", test_wav)
    print("Prediction:", transcribe(test_wav))
