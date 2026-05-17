import argparse
import io
import json
import os
import re
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
from datasets import Audio, load_dataset


DEFAULT_PROMPT = "請把這段台語語音逐字轉寫成文字，只輸出轉寫結果。"


def normalize_text(text, mode):
    text = (text or "").strip()
    if mode == "han_only":
        text = re.sub(r"[（(][^（）()]*[)）]", "", text).strip()
    return re.sub(r"\s+", " ", text)


def audio_to_bytes(value):
    if value is None:
        return None
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    if isinstance(value, str) and os.path.exists(value):
        with open(value, "rb") as f:
            return f.read()
    if isinstance(value, dict):
        if value.get("bytes"):
            return value["bytes"]
        if value.get("array") is not None:
            array = value["array"]
            sr = int(value.get("sampling_rate") or 16000)
            buf = io.BytesIO()
            sf.write(buf, np.asarray(array, dtype=np.float32), sr, format="WAV")
            return buf.getvalue()
        path = value.get("path")
        if path and os.path.exists(path):
            with open(path, "rb") as f:
                return f.read()
    return None


def pick_first(row, names):
    for name in names:
        if name in row and row[name] is not None:
            return row[name]
    return None


def main():
    parser = argparse.ArgumentParser(description="Prepare Taiwanese Hokkien ASR parquet for MiniMind-O LoRA")
    parser.add_argument("--dataset", default="adi-gov-tw/Taiwan-Tongues-ASR-CE-dataset-hokkien")
    parser.add_argument("--name", default=None, help="Optional HF dataset config name")
    parser.add_argument("--split", default="train")
    parser.add_argument("--audio_column", default="mp3,audio,path")
    parser.add_argument("--text_column", default="txt,sentence,text,transcript")
    parser.add_argument("--out", default="../dataset/taigi_asr_lora.parquet")
    parser.add_argument("--max_samples", type=int, default=200)
    parser.add_argument("--min_chars", type=int, default=1)
    parser.add_argument("--max_chars", type=int, default=160)
    parser.add_argument("--text_mode", choices=["raw", "han_only"], default="raw")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--streaming", type=int, choices=[0, 1], default=1)
    args = parser.parse_args()

    audio_columns = [x.strip() for x in args.audio_column.split(",") if x.strip()]
    text_columns = [x.strip() for x in args.text_column.split(",") if x.strip()]
    ds = load_dataset(args.dataset, args.name, split=args.split, streaming=bool(args.streaming))
    try:
        ds = ds.cast_column(audio_columns[0], Audio(decode=True))
    except Exception:
        pass

    rows = []
    skipped = 0
    for row in ds:
        raw_text = pick_first(row, text_columns)
        text = normalize_text(raw_text, args.text_mode)
        if not (args.min_chars <= len(text) <= args.max_chars):
            skipped += 1
            continue
        audio_bytes = audio_to_bytes(pick_first(row, audio_columns))
        if not audio_bytes:
            skipped += 1
            continue
        conversations = [
            {"role": "user", "content": args.prompt},
            {"role": "assistant", "content": text},
        ]
        rows.append({
            "conversations": json.dumps(conversations, ensure_ascii=False),
            "question_audios": [audio_bytes],
            "source": args.dataset,
            "transcript": text,
        })
        if args.max_samples and len(rows) >= args.max_samples:
            break

    if not rows:
        raise RuntimeError(f"No rows written. skipped={skipped}; check dataset columns and access.")
    out_path = os.path.abspath(os.path.join(os.path.dirname(__file__), args.out))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), out_path)
    print(f"Wrote {len(rows)} Taigi ASR rows -> {out_path} (skipped={skipped})")


if __name__ == "__main__":
    main()
