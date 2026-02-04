import pandas as pd
import numpy as np
import librosa
from pathlib import Path
from dataclasses import dataclass
import torch
import jiwer

from datasets import Dataset
from transformers import (
    Wav2Vec2Processor,
    Wav2Vec2ForCTC,
    TrainingArguments,
    Trainer
)

PROJECT = Path(__file__).resolve().parents[1]
WORK_DIR = PROJECT / "work"
MANIFEST_PATH = WORK_DIR / "audio_manifest.csv"
OUT_DIR = PROJECT / "wav2vec2-finetuned"

MODEL_NAME = "jonatasgrosman/wav2vec2-large-xlsr-53-arabic"


def load_dataset_from_manifest(csv_path: Path):
    df = pd.read_csv(csv_path)

    if "file" not in df.columns or "text" not in df.columns:
        raise ValueError("audio_manifest.csv must contain columns: file, text")

    df["text"] = df["text"].astype(str).str.strip()

    df = df[df["file"].apply(lambda p: Path(p).exists())]
    df = df[df["text"].str.len() > 0]

    audio_arrays = []
    keep_rows = []

    files = df["file"].tolist()
    for i, p in enumerate(files):
        try:
            audio, _ = librosa.load(p, sr=16000)
            if audio is None or len(audio) == 0:
                continue
            audio_arrays.append(audio.astype(np.float32))
            keep_rows.append(i)
        except Exception:
            continue

    df = df.iloc[keep_rows].copy()
    df["audio"] = audio_arrays

    print("Loaded valid samples:", len(df))
    if len(df) == 0:
        raise ValueError("No valid samples after filtering. Check your manifest and wav files.")

    return Dataset.from_pandas(df, preserve_index=False)


def prepare_batch(batch, processor: Wav2Vec2Processor):
    audio = np.asarray(batch["audio"], dtype=np.float32)
    if audio.ndim != 1 or len(audio) == 0:
        raise ValueError("Bad audio (empty or not 1D).")

    inputs = processor(audio, sampling_rate=16000)
    batch["input_values"] = inputs.input_values[0]

    text = batch.get("text", "")
    if text is None or (isinstance(text, float) and np.isnan(text)):
        text = ""
    text = str(text).strip()
    if not text:
        raise ValueError("Bad text (empty).")

    batch["labels"] = processor.tokenizer(text).input_ids
    return batch


@dataclass
class DataCollatorCTCWithPadding:
    processor: Wav2Vec2Processor
    padding: bool = True

    def __call__(self, features):
        input_features = [{"input_values": f["input_values"]} for f in features]
        label_features = [{"input_ids": f["labels"]} for f in features]

        batch = self.processor.pad(
            input_features,
            padding=self.padding,
            return_tensors="pt"
        )

        labels_batch = self.processor.pad(
            labels=label_features,
            padding=self.padding,
            return_tensors="pt"
        )

        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )
        batch["labels"] = labels
        return batch


def compute_metrics_fn(processor):
    def compute_metrics(pred):
        pred_ids = np.argmax(pred.predictions, axis=-1)
        pred.label_ids[pred.label_ids == -100] = processor.tokenizer.pad_token_id

        pred_str = processor.batch_decode(pred_ids)
        label_str = processor.batch_decode(pred.label_ids, group_tokens=False)
        return {"wer": jiwer.wer(label_str, pred_str)}
    return compute_metrics


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Training device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
        torch.backends.cudnn.benchmark = True

    print("[1] Loading manifest dataset...")
    ds = load_dataset_from_manifest(MANIFEST_PATH)

    print("[2] Loading processor/model...")
    processor = Wav2Vec2Processor.from_pretrained(MODEL_NAME)

    model = Wav2Vec2ForCTC.from_pretrained(
        MODEL_NAME,
        ctc_loss_reduction="mean",
        pad_token_id=processor.tokenizer.pad_token_id,
        vocab_size=len(processor.tokenizer),
        use_safetensors=True
    )

    model.to(device)

    try:
        model.gradient_checkpointing_enable()
    except Exception:
        pass

    ds = ds.train_test_split(test_size=0.1, seed=42)

    print("[3] Preparing features...")

    def safe_map(example):
        try:
            return prepare_batch(example, processor)
        except Exception as e:
            print("BAD SAMPLE -> file:", example.get("file"), "| error:", repr(e))
            raise

    ds = ds.map(safe_map, remove_columns=ds["train"].column_names)

    data_collator = DataCollatorCTCWithPadding(processor=processor)

    training_args = TrainingArguments(
        output_dir=str(OUT_DIR),

        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=2,

        num_train_epochs=3,
        fp16=(device.type == "cuda"),

        dataloader_num_workers=0,
        dataloader_pin_memory=(device.type == "cuda"),

        learning_rate=1e-4,
        warmup_steps=100,

        logging_steps=50,
        report_to="none"
    )

    # ✅ FIX: removed tokenizer=...
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["test"],
        data_collator=data_collator,
        compute_metrics=compute_metrics_fn(processor)
    )

    print("[4] Training...")
    trainer.train()

    print("[5] Saving...")
    model.save_pretrained(str(OUT_DIR))
    processor.save_pretrained(str(OUT_DIR))
    print(f"[DONE] Saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
