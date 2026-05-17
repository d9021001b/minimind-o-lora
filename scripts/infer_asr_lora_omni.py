import argparse
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import librosa
import numpy as np
import soundfile as sf
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from model.model_omni import MiniMindOmni
from model.model_lora_omni import apply_lora_omni, load_lora_omni


def load_audio_features(path, processor):
    wav, sr = sf.read(path)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        wav = librosa.resample(wav.astype(float), orig_sr=sr, target_sr=16000)
    inputs = processor(wav.astype(np.float32), sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
    valid_len = inputs.attention_mask.sum().item()
    return inputs.input_features.squeeze(0), valid_len


def main():
    parser = argparse.ArgumentParser(description="Run MiniMind-O ASR with a Taiwanese Hokkien LoRA adapter")
    parser.add_argument("--load_from", default="minimind-3o")
    parser.add_argument("--audio_encoder_dir", default="../model/SenseVoiceSmall")
    parser.add_argument("--lora_path", default="../out/lora/taigi_asr.pth")
    parser.add_argument("--target", choices=["asr", "audio", "thinker", "all_square"], default="asr")
    parser.add_argument("--audio", required=True)
    parser.add_argument("--prompt", default="請把這段台語語音逐字轉寫成文字，只輸出轉寫結果。")
    parser.add_argument("--max_new_tokens", type=int, default=160)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.load_from, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.load_from, trust_remote_code=True)
    audio_encoder, audio_processor = MiniMindOmni.load_sensevoice(args.audio_encoder_dir)
    object.__setattr__(model, "audio_encoder", audio_encoder)
    object.__setattr__(model, "audio_processor", audio_processor)
    apply_lora_omni(model, target=args.target)
    load_lora_omni(model, args.lora_path)
    model = model.half().eval().to(args.device)
    if model.audio_encoder is not None:
        model.audio_encoder.to(args.device)

    mel, valid_len = load_audio_features(args.audio, audio_processor)
    audio_inputs = mel.unsqueeze(0).to(args.device)
    audio_lens = torch.tensor([valid_len], device=args.device)
    content = args.prompt + "\n\n" + model.config.audio_special_token * (valid_len or 1)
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
            audio_inputs=audio_inputs,
            audio_lens=audio_lens,
        ):
            if tokens is not None:
                last_tokens = tokens
    print(tokenizer.decode(last_tokens[0], skip_special_tokens=True) if last_tokens is not None else "")


if __name__ == "__main__":
    main()
