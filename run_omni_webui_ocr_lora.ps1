$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:GRADIO_ANALYTICS_ENABLED = "False"

Push-Location "$PSScriptRoot\scripts"
try {
    & "..\.venv\Scripts\python.exe" "web_demo_omni.py" `
        --load_from "." `
        --port 8767 `
        --device "cuda" `
        --lora_path "..\out\lora\ocr_tainan_wide.pth" `
        --lora_target "ocr_wide" `
        --lora_rank 8 `
        --lora_alpha 16
}
finally {
    Pop-Location
}
