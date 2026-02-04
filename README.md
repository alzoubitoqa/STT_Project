🎙️ Arabic Speech-to-Text (STT) using Wav2Vec2

This project implements an Arabic Speech-to-Text (STT) system using Wav2Vec2 from Hugging Face.
The model converts Arabic speech audio into written text and supports GPU acceleration for fast inference and training.

🚀 Features

Arabic speech recognition using Wav2Vec2ForCTC

Supports WAV / MP3 audio formats

Audio resampling to 16kHz (required for Wav2Vec2)

GPU support (CUDA) for faster inference

Simple Streamlit web interface (local)

Clean and modular Python code (VS Code friendly)

🧠 Model

Base model: jonatasgrosman/wav2vec2-large-xlsr-53-arabic

Fine-tuned on Arabic speech data

Framework: PyTorch + Transformers

📁 Project Structure
STT/
│── .venv/                     # Python virtual environment
│── data/                      # Dataset / audio files
│── scripts/                   # Training & preprocessing scripts
│   ├── 1_extract_and_clean.py
│   ├── 2_make_manifest.py
│   ├── 3_train_ctc.py
│   └── 4_infer.py
│── wav2vec2-finetuned/         # Saved fine-tuned model
│── app_local.py                # Streamlit app (local)
│── infer_local.py              # Command-line inference
│── requirements.txt
│── README.md

⚙️ Environment Setup
1️⃣ Create & activate virtual environment
python -m venv .venv
.\.venv\Scripts\activate

2️⃣ Install dependencies
pip install --upgrade pip

pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install transformers datasets librosa soundfile jiwer accelerate streamlit

3️⃣ Verify GPU (optional but recommended)
python - <<EOF
import torch
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))
EOF

▶️ Run Inference (Command Line)

Edit infer_local.py:

MODEL_PATH = "wav2vec2-finetuned"
AUDIO_PATH = "test.wav"


Run:

python infer_local.py


Output:

Transcript:
[Arabic text output]

🌐 Run Streamlit App (Local)
streamlit run app_local.py


Then open:

http://localhost:8501


Upload an Arabic audio file and click Transcribe.

📊 Training (Optional)

To fine-tune the model:

python scripts/3_train_ctc.py


Features:

CTC loss

Gradient checkpointing

GPU acceleration

Word Error Rate (WER) evaluation

📌 Notes

Audio must be mono, 16kHz

First inference may take longer due to model loading

Large models require sufficient RAM / GPU memory

📄 License

This project is released under the Apache 2.0 License.

👩‍💻 Author

Toqa Alzoubi
AI & Robotics | Machine Learning | Speech Recognition

🔗 GitHub: https://github.com/alzoubitoqa

⭐ Future Improvements

Timestamped transcription

Speaker diarization

Model quantization for deployment

REST API using FastAPI

Web deployment