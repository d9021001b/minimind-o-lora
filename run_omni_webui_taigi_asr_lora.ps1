$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"

Push-Location "$PSScriptRoot\scripts"
try {
    & "..\.venv\Scripts\python.exe" "web_demo_omni.py" `
        --models_dir "." `
        --default_model "minimind-3o" `
        --audio_encoder "..\model\SenseVoiceSmall" `
        --vision_model "..\model\siglip2-base-p32-256-ve" `
        --lora_path "..\out\lora\taigi_asr.pth" `
        --lora_target "asr" `
        --server_port 8888
}
finally {
    Pop-Location
}
