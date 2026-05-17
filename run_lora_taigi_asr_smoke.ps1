$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"

Push-Location "$PSScriptRoot\trainer"
try {
    & "..\.venv\Scripts\python.exe" "train_lora_asr_omni.py" `
        --data_path "..\dataset\taigi_asr_lora.parquet" `
        --lora_name "taigi_asr" `
        --epochs 1 `
        --batch_size 1 `
        --learning_rate 1e-4 `
        --rank 8 `
        --alpha 16 `
        --target "asr" `
        --dtype "float16" `
        --max_seq_len 512 `
        --log_interval 1 `
        --save_interval 20 `
        --max_steps 3
}
finally {
    Pop-Location
}
