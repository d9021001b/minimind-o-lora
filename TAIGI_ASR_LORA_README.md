# MiniMind-O 台語 ASR LoRA 補充說明

這組腳本用於把台語語音資料轉成 MiniMind-O 可讀的 ASR 微調資料，並用 LoRA 強化「語音輸入 -> 文字轉錄」能力。

## 資料來源

預設使用 Hugging Face 上的 `adi-gov-tw/Taiwan-Tongues-ASR-CE-dataset-hokkien`，它是台灣語音 ASR 資料集，資料格式含音訊與文字欄位，適合用來做台語 ASR pipeline 驗證與微調。

Mozilla Common Voice `nan-tw` 也可以用於 ASR 訓練，但新版資料由 Mozilla Data Collective 發布，完整包約數百 MB，且條款禁止嘗試識別說話者，也禁止重新代管或重新分享原始資料。若要使用完整 Common Voice，請從官方來源下載並遵守其條款。

## 本機流程

先產生台語 ASR LoRA 訓練用 parquet：

```powershell
.\run_prepare_taigi_asr_lora_data.ps1
```

執行短版 LoRA smoke test：

```powershell
.\run_lora_taigi_asr_smoke.ps1
```

用指定音訊檔做 LoRA ASR 推論：

```powershell
.\.venv\Scripts\python.exe .\scripts\infer_asr_lora_omni.py `
  --load_from .\scripts\minimind-3o `
  --audio_encoder_dir .\model\SenseVoiceSmall `
  --lora_path .\out\lora\taigi_asr.pth `
  --target asr `
  --audio path\to\taigi.wav
```

啟動載入台語 ASR LoRA adapter 的 WebUI：

```powershell
.\run_omni_webui_taigi_asr_lora.ps1
```

## 主要檔案

| 檔案 | 用途 |
|---|---|
| `scripts/prepare_taigi_asr_lora_dataset.py` | 從 Hugging Face 串流下載台語 ASR 樣本並轉成 parquet |
| `trainer/train_lora_asr_omni.py` | MiniMind-O 台語 ASR LoRA 微調 |
| `scripts/infer_asr_lora_omni.py` | 載入 ASR LoRA adapter 做單檔語音轉錄 |
| `run_prepare_taigi_asr_lora_data.ps1` | 預設產生 200 筆台語 ASR 訓練資料 |
| `run_lora_taigi_asr_smoke.ps1` | 預設跑 3 step 的訓練煙霧測試 |
| `run_omni_webui_taigi_asr_lora.ps1` | WebUI 載入台語 ASR LoRA adapter |

## 注意事項

- `dataset/*.parquet` 與 `out/lora/*.pth` 預設不提交到 GitHub。
- 單次 smoke test 只能確認流程可跑，不代表 ASR 品質已改善。
- 台語資料常混合漢字、台羅與白話字；若只想訓練漢字輸出，可在 dataset 腳本加入 `--text_mode han_only`。
- 請勿重新上傳或代管原始語音資料；發布模型時只發布自己訓練出的 LoRA adapter，並保留資料來源與授權說明。
