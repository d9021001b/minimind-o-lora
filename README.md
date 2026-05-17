# MiniMind-O OCR LoRA 微調專案

這個 repository 是以 [jingyaogong/minimind-o](https://github.com/jingyaogong/minimind-o) 為基礎整理的本地 GPU 微調版本，重點放在 MiniMind-O 多模態模型的 OCR 圖片文字辨識 LoRA 微調、測試與 WebUI 載入流程。

本 repo 只保存程式碼、腳本與文件；MiniMind-O 權重、視覺 / 語音 encoder、OCR parquet dataset、LoRA checkpoint 與本機 virtualenv 都刻意排除在 Git 之外，避免把大型檔案或本機產物推上 GitHub。

## 這個 fork 新增了什麼

- OCR 圖片資料集準備腳本，可使用本機圖片，例如 `台南高鐵.jpg`，也可搭配 Hugging Face OCR dataset 產生訓練資料。
- MiniMind-O 的 LoRA wrapper，支援針對 vision / thinker / OCR 相關 linear layer 做低秩微調。
- OCR LoRA 訓練腳本與 smoke test 腳本，方便先用小批次確認 GPU 訓練流程。
- OCR LoRA 推論腳本，可載入 base MiniMind-O 與 LoRA adapter 測試圖片文字辨識。
- 台語 ASR LoRA 腳本，可下載台語語音資料並微調「語音輸入 -> 文字轉錄」能力。
- Heuristic Skill Layer，可在不載入 LoRA、不更新權重的情況下，用 skill card、few-shot 與規則強化特定任務行為。
- Gradio WebUI 啟動腳本，支援在 WebUI 中載入 OCR LoRA adapter。
- `.gitignore` 已排除本機模型、dataset、checkpoint、log、cache 與 `.venv/`。

## 本機需要準備的模型資源

請先在本機下載 MiniMind-O 需要的 base assets。預設路徑如下：

```text
scripts/minimind-3o
model/mimi
model/SenseVoiceSmall
model/siglip2-base-p32-256-ve
```

這些資料夾通常會包含大型權重檔，不會提交到 GitHub。可以依照上游 MiniMind-O 的說明，或用 `huggingface_hub.snapshot_download` 下載對應資源。

## 快速流程

準備 OCR LoRA parquet dataset：

```powershell
.\run_prepare_ocr_lora_data.ps1
```

執行短版 LoRA smoke test：

```powershell
.\run_lora_ocr_smoke.ps1
```

啟動一般 MiniMind-O WebUI：

```powershell
.\run_omni_webui.ps1
```

啟動載入 OCR LoRA adapter 的 WebUI：

```powershell
.\run_omni_webui_ocr_lora.ps1
```

準備台語 ASR LoRA dataset：

```powershell
.\run_prepare_taigi_asr_lora_data.ps1
```

執行台語 ASR LoRA smoke test：

```powershell
.\run_lora_taigi_asr_smoke.ps1
```

啟動載入台語 ASR LoRA adapter 的 WebUI：

```powershell
.\run_omni_webui_taigi_asr_lora.ps1
```

啟動不使用 LoRA、只套用 heuristic skills 的 WebUI：

```powershell
.\run_omni_webui_heuristic_skills.ps1
```

## 主要檔案

| 檔案 | 用途 |
|---|---|
| `scripts/prepare_ocr_lora_dataset.py` | 建立 OCR LoRA 訓練用 parquet dataset |
| `trainer/train_lora_ocr_omni.py` | MiniMind-O OCR LoRA 微調腳本 |
| `scripts/infer_ocr_lora_omni.py` | OCR LoRA 推論測試腳本 |
| `scripts/prepare_taigi_asr_lora_dataset.py` | 建立台語 ASR LoRA 訓練用 parquet dataset |
| `trainer/train_lora_asr_omni.py` | MiniMind-O 台語 ASR LoRA 微調腳本 |
| `scripts/infer_asr_lora_omni.py` | 台語 ASR LoRA 單檔語音推論腳本 |
| `scripts/heuristic_skill_layer.py` | 不更新權重的 heuristic skill prompt layer |
| `heuristic_skills/skills.json` | 台語 ASR、OCR、台灣地名保護等 skill cards |
| `model/model_lora_omni.py` | LoRA layer 包裝、儲存與載入工具 |
| `scripts/web_demo_omni.py` | 已加上 `--lora_path` 等參數，可在 WebUI 載入 LoRA |
| `OCR_LORA_README.md` | OCR LoRA 補充說明 |
| `TAIGI_ASR_LORA_README.md` | 台語 ASR LoRA 補充說明 |
| `HEURISTIC_SKILLS_README.md` | Heuristic Skill Layer 補充說明 |
| `README_upstream_zh-CN.md` | 上游 MiniMind-O 原始簡中說明 |
| `README_en.md` | 上游 MiniMind-O 英文說明 |

## 注意事項

- 請不要把 Hugging Face token、GitHub token、NVIDIA API key、Gmail 密碼、cookie 或任何私密金鑰寫進 repo。
- `out/` 裡的 LoRA checkpoint 預設不提交；如果要發布 adapter，建議另外用 Hugging Face Hub 或 GitHub Release 管理。
- OCR 品質取決於訓練圖片與標註品質；單張圖片只能做流程驗證，實際改善需要更多同版型、同語言、同解析度範圍的 OCR 樣本。
- 這個 repo 目前以 Windows + PowerShell + 本地 NVIDIA GPU 環境為主要使用情境。

## 上游專案

MiniMind-O 原始專案、模型架構與完整訓練說明請參考：

- GitHub: [jingyaogong/minimind-o](https://github.com/jingyaogong/minimind-o)
- Hugging Face collection: [jingyaogong/minimind-o](https://huggingface.co/collections/jingyaogong/minimind-o)
- Technical report: [MiniMind-O Technical Report](http://arxiv.org/abs/2605.03937)
