$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"

& "$PSScriptRoot\.venv\Scripts\python.exe" "$PSScriptRoot\scripts\prepare_ocr_lora_dataset.py" `
    --tainan-image "$PSScriptRoot\..\台南高鐵.jpg" `
    --out "$PSScriptRoot\dataset\ocr_lora_tainan.parquet" `
    --hf-limit 80
