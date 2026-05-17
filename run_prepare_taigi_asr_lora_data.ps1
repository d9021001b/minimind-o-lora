$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"

Push-Location "$PSScriptRoot\scripts"
try {
    & "..\.venv\Scripts\python.exe" "prepare_taigi_asr_lora_dataset.py" `
        --dataset "adi-gov-tw/Taiwan-Tongues-ASR-CE-dataset-hokkien" `
        --split "train" `
        --out "..\dataset\taigi_asr_lora.parquet" `
        --max_samples 200 `
        --text_mode "raw"
}
finally {
    Pop-Location
}
