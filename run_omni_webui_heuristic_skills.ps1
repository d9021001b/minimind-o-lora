$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"

Push-Location "$PSScriptRoot\scripts"
try {
    & "..\.venv\Scripts\python.exe" "web_demo_omni.py" `
        --load_from "." `
        --audio_encoder "..\model\SenseVoiceSmall" `
        --vision_model "..\model\siglip2-base-p32-256-ve" `
        --lora_path "none" `
        --heuristic_skills "..\heuristic_skills\skills.json" `
        --port 8888
}
finally {
    Pop-Location
}
