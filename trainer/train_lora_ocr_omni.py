import argparse
import os
import sys
import time
from contextlib import nullcontext

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from dataset.omni_dataset import OmniDataset
from model.model_omni import MiniMindOmni
from model.model_lora_omni import apply_lora_omni, save_lora_omni
from trainer.train_sft_omni import omni_collate_fn


def main():
    parser = argparse.ArgumentParser(description="MiniMind-O OCR LoRA fine-tuning")
    parser.add_argument("--load_from", default="../scripts/minimind-3o")
    parser.add_argument("--vision_dir", default="../model/siglip2-base-p32-256-ve")
    parser.add_argument("--data_path", default="../dataset/ocr_lora_tainan.parquet")
    parser.add_argument("--save_dir", default="../out/lora")
    parser.add_argument("--lora_name", default="ocr_tainan")
    parser.add_argument("--target", choices=["ocr", "ocr_wide", "thinker", "vision", "all_square"], default="ocr")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--max_seq_len", type=int, default=384)
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--log_interval", type=int, default=1)
    parser.add_argument("--save_interval", type=int, default=50)
    parser.add_argument("--max_steps", type=int, default=0)
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.load_from, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.load_from, trust_remote_code=True)
    vision_encoder, vision_processor = MiniMindOmni.load_vision(args.vision_dir)
    object.__setattr__(model, "vision_encoder", vision_encoder)
    object.__setattr__(model, "vision_processor", vision_processor)
    model = model.to(args.device)
    if model.vision_encoder is not None:
        model.vision_encoder.to(args.device)

    for param in model.parameters():
        param.requires_grad = False
    wrapped = apply_lora_omni(model, rank=args.rank, alpha=args.alpha, dropout=args.dropout, target=args.target)
    lora_params = [p for p in model.parameters() if p.requires_grad]
    print(f"Wrapped LoRA modules: {len(wrapped)}")
    print(f"Trainable LoRA params: {sum(p.numel() for p in lora_params) / 1e6:.3f}M")

    train_ds = OmniDataset(
        args.data_path,
        tokenizer,
        audio_processor=None,
        vision_processor=vision_processor,
        max_length=args.max_seq_len,
        image_token_len=model.config.image_token_len,
        scheduled_sampling=0.0,
    )
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=omni_collate_fn, num_workers=args.num_workers)
    optimizer = optim.AdamW(lora_params, lr=args.learning_rate)
    scaler = torch.cuda.amp.GradScaler(enabled=args.dtype == "float16" and "cuda" in args.device)
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    autocast_ctx = torch.cuda.amp.autocast(dtype=dtype) if "cuda" in args.device else nullcontext()
    loss_fct = nn.CrossEntropyLoss(reduction="none")

    global_step = 0
    start = time.time()
    model.train()
    for epoch in range(args.epochs):
        for input_ids, labels, audio_labels, audio_inputs, audio_lens, pixel_values, spk_emb in loader:
            global_step += 1
            input_ids = input_ids.to(args.device)
            labels = labels.to(args.device)
            if pixel_values is not None:
                pixel_values = {k: v.to(args.device) for k, v in pixel_values.items()} if hasattr(pixel_values, "keys") else pixel_values.to(args.device)
            spk_emb = spk_emb.to(args.device)

            with autocast_ctx:
                res = model(input_ids, pixel_values=pixel_values, spk_emb=spk_emb)
                loss_raw = loss_fct(res.logits.reshape(-1, res.logits.size(-1)), labels.reshape(-1))
                mask = (labels.reshape(-1) != -100).float()
                loss = (loss_raw * mask).sum() / (mask.sum() + 1e-9)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

            if global_step % args.log_interval == 0:
                elapsed = time.time() - start
                print(f"Epoch[{epoch + 1}/{args.epochs}] step={global_step} loss={loss.item():.4f} elapsed={elapsed:.1f}s")
            if global_step % args.save_interval == 0:
                save_lora_omni(model, os.path.join(args.save_dir, f"{args.lora_name}.pth"))
            if args.max_steps and global_step >= args.max_steps:
                save_lora_omni(model, os.path.join(args.save_dir, f"{args.lora_name}.pth"))
                print(f"Saved LoRA -> {os.path.join(args.save_dir, f'{args.lora_name}.pth')}")
                return

    save_lora_omni(model, os.path.join(args.save_dir, f"{args.lora_name}.pth"))
    print(f"Saved LoRA -> {os.path.join(args.save_dir, f'{args.lora_name}.pth')}")


if __name__ == "__main__":
    main()
