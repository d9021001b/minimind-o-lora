$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$env:GRADIO_ANALYTICS_ENABLED = "False"

Push-Location "$PSScriptRoot\scripts"
try {
    & "..\.venv\Scripts\python.exe" "web_demo_omni.py" `
        --load_from "." `
        --port 8767 `
        --device "cuda"
}
finally {
    Pop-Location
}
