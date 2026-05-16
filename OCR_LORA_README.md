# MiniMind-O OCR LoRA 補充說明

這個補充模組讓 repo 維持「只提交程式碼與文件」的狀態。已下載的 MiniMind-O 權重、encoder assets、產生出的 parquet dataset，以及 LoRA checkpoint 都刻意排除在 Git 之外。

## 本機流程

準備 OCR parquet dataset：

```powershell
.\run_prepare_ocr_lora_data.ps1
```

執行短版 LoRA smoke test：

```powershell
.\run_lora_ocr_smoke.ps1
```

啟動已載入 OCR LoRA adapter 的 Gradio WebUI：

```powershell
.\run_omni_webui_ocr_lora.ps1
```

OCR LoRA 腳本預期本機已存在 MiniMind-O base assets：

- `scripts/minimind-3o`
- `model/mimi`
- `model/SenseVoiceSmall`
- `model/siglip2-base-p32-256-ve`

請依照上游 MiniMind-O 說明，或使用 `huggingface_hub.snapshot_download` 下載這些資源。不要把它們提交到 GitHub。

## 注意事項

範例 OCR dataset 腳本可以讀取父層工作目錄中的本機圖片 `台南高鐵.jpg`，也可以選擇性加入 `priyank-m/chinese_text_recognition` 的樣本。若要做可重複使用的訓練集，請改成自己的 OCR 截圖與人工校正標註。
