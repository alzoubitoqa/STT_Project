import streamlit as st
import torch
import librosa
import numpy as np
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
import tempfile

MODEL_PATH = "wav2vec2-finetuned"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

st.title("Arabic Speech-to-Text (Local)")

@st.cache_resource
def load_model():
    processor = Wav2Vec2Processor.from_pretrained(MODEL_PATH)
    model = Wav2Vec2ForCTC.from_pretrained(MODEL_PATH).to(device)
    model.eval()
    return processor, model

uploaded = st.file_uploader("Upload audio", type=["wav", "mp3"])

if uploaded:
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp.write(uploaded.read())
        path = tmp.name

    audio, _ = librosa.load(path, sr=16000)
    audio = np.asarray(audio, dtype=np.float32)

    if st.button("Transcribe"):
        processor, model = load_model()
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt", padding=True)

        with torch.no_grad():
            logits = model(inputs.input_values.to(device)).logits

        pred_ids = torch.argmax(logits, dim=-1)
        text = processor.batch_decode(pred_ids)[0]

        st.subheader("Transcript")
        st.write(text)
