import argparse
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer

from model.model_omni import MiniMindOmni
from model.model_lora_omni import apply_lora_omni, load_lora_omni


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--load_from", default="minimind-3o")
    parser.add_argument("--vision_dir", default="../model/siglip2-base-p32-256-ve")
    parser.add_argument("--lora_path", default="../out/lora/ocr_tainan.pth")
    parser.add_argument("--target", choices=["ocr", "ocr_wide", "thinker", "vision", "all_square"], default="ocr")
    parser.add_argument("--image", default="../../台南高鐵.jpg")
    parser.add_argument("--prompt", default="請逐字辨識圖片中的所有可見文字，保留換行，只輸出 OCR 結果。")
    parser.add_argument("--max_new_tokens", type=int, default=180)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.load_from, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.load_from, trust_remote_code=True)
    vision_encoder, vision_processor = MiniMindOmni.load_vision(args.vision_dir)
    object.__setattr__(model, "vision_encoder", vision_encoder)
    object.__setattr__(model, "vision_processor", vision_processor)
    apply_lora_omni(model, target=args.target)
    load_lora_omni(model, args.lora_path)
    model = model.half().eval().to(args.device)
    if model.vision_encoder is not None:
        model.vision_encoder.to(args.device)

    image = Image.open(args.image).convert("RGB")
    pixel_values = {k: v.to(args.device) for k, v in vision_processor(images=image, return_tensors="pt").items()}
    content = args.prompt + "\n\n" + model.config.image_special_token * model.config.image_token_len
    messages = [{"role": "user", "content": content}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(args.device)

    last_tokens = None
    with torch.no_grad():
        for tokens, _audio_frame in model.stream_generate(
            inputs.input_ids,
            eos_token_id=tokenizer.eos_token_id,
            max_new_tokens=args.max_new_tokens,
            temperature=0.2,
            top_p=0.9,
            rp=1.0,
            use_cache=True,
            pixel_values=pixel_values,
        ):
            if tokens is not None:
                last_tokens = tokens
    print(tokenizer.decode(last_tokens[0], skip_special_tokens=True) if last_tokens is not None else "")


if __name__ == "__main__":
    main()
