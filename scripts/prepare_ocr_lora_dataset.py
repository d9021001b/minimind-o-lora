import argparse
import io
import json
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageOps, ImageEnhance


TAINAN_GT = """左營 -> 台南*
出發: 2026-05-18 13:56

0830
13:25 -> 13:40
00:15
(1站)

南港
0646
10-12
13:35 -> 13:47
00:12
(1站)

南港
0648
9-12
14:00 -> 14:12
00:12
(1站)"""


PROMPTS = [
    "<image>\n請逐字辨識圖片中的所有可見文字，保留換行，只輸出 OCR 結果。",
    "<image>\nExtract all visible text from this image. Preserve line breaks. Output OCR text only.",
    "<image>\n這是一張交通票務截圖。請把畫面上的文字完整轉錄，不要解釋。",
]


def image_to_bytes(image, fmt="JPEG"):
    buf = io.BytesIO()
    if image.mode not in ("RGB", "L"):
        image = image.convert("RGB")
    image.save(buf, format=fmt, quality=95)
    return buf.getvalue()


def make_row(image_bytes, answer, prompt):
    conversations = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": answer.strip()},
    ]
    return {
        "conversations": json.dumps(conversations, ensure_ascii=False),
        "image_bytes": image_bytes,
    }


def add_tainan_rows(rows, image_path):
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    crops = [
        ("full", img, TAINAN_GT),
        ("header", img.crop((0, 0, w, min(h, 170))), "左營 -> 台南*\n出發: 2026-05-18 13:56"),
        ("middle_train", img.crop((40, 290, w - 40, 565)), "南港\n0646\n10-12\n13:35 -> 13:47\n00:12\n(1站)"),
        ("selected_train", img.crop((40, 565, w - 40, h)), "南港\n0648\n9-12\n14:00 -> 14:12\n00:12\n(1站)"),
    ]
    for _, crop, answer in crops:
        variants = [
            crop,
            ImageEnhance.Contrast(crop).enhance(1.25),
            ImageOps.grayscale(crop).convert("RGB"),
        ]
        for variant in variants:
            rows.append(make_row(image_to_bytes(variant), answer, random.choice(PROMPTS)))


def add_hf_rows(rows, repo, split, limit):
    if limit <= 0:
        return
    from datasets import load_dataset

    ds = load_dataset(repo, split=split, streaming=True)
    for ex in ds:
        image = ex.get("image")
        text = ex.get("text") or ex.get("label") or ex.get("caption") or ex.get("ocr_text")
        if image is None or not text:
            continue
        if hasattr(image, "convert"):
            image = image.convert("RGB")
        else:
            image = Image.open(image).convert("RGB")
        rows.append(make_row(image_to_bytes(image), str(text), random.choice(PROMPTS)))
        if len(rows) >= limit:
            break


def write_parquet(rows, out_path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=pa.schema([
        ("conversations", pa.large_string()),
        ("image_bytes", pa.binary()),
    ]))
    pq.write_table(table, out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tainan-image", default="../台南高鐵.jpg")
    parser.add_argument("--out", default="../dataset/ocr_lora_tainan.parquet")
    parser.add_argument("--hf-repo", default="priyank-m/chinese_text_recognition")
    parser.add_argument("--hf-split", default="train")
    parser.add_argument("--hf-limit", type=int, default=80)
    args = parser.parse_args()

    rows = []
    image_path = Path(args.tainan_image).resolve()
    if image_path.exists():
        add_tainan_rows(rows, image_path)
    add_hf_rows(rows, args.hf_repo, args.hf_split, args.hf_limit + len(rows))
    out_path = Path(args.out).resolve()
    write_parquet(rows, out_path)
    print(f"Wrote {len(rows)} OCR rows -> {out_path}")


if __name__ == "__main__":
    main()
