# MiniMind-O OCR LoRA Add-on

This add-on keeps the repository source-only. Downloaded MiniMind-O weights, encoder assets, generated parquet datasets, and LoRA checkpoints are intentionally excluded from Git.

## Local Workflow

Prepare the OCR parquet dataset:

```powershell
.\run_prepare_ocr_lora_data.ps1
```

Run a short LoRA smoke test:

```powershell
.\run_lora_ocr_smoke.ps1
```

Start the Gradio WebUI with an OCR LoRA adapter:

```powershell
.\run_omni_webui_ocr_lora.ps1
```

The OCR LoRA runner expects the base MiniMind-O assets to exist locally:

- `scripts/minimind-3o`
- `model/mimi`
- `model/SenseVoiceSmall`
- `model/siglip2-base-p32-256-ve`

Use the upstream MiniMind-O instructions or `huggingface_hub.snapshot_download` to fetch those assets. Do not commit them to GitHub.

## Notes

The example OCR dataset script can consume a local image named `台南高鐵.jpg` from the parent workspace and optionally samples from `priyank-m/chinese_text_recognition`. Replace that local image with your own OCR screenshots for a reusable training set.
