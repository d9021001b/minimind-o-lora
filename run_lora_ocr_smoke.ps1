$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"

Push-Location "$PSScriptRoot\trainer"
try {
    & "..\.venv\Scripts\python.exe" "train_lora_ocr_omni.py" `
        --data_path "..\dataset\ocr_lora_tainan.parquet" `
        --lora_name "ocr_tainan" `
        --epochs 1 `
        --batch_size 1 `
        --learning_rate 1e-4 `
        --rank 8 `
        --alpha 16 `
        --target "ocr_wide" `
        --dtype "float16" `
        --max_seq_len 384 `
        --log_interval 1 `
        --save_interval 20 `
        --max_steps 3
}
finally {
    Pop-Location
}
