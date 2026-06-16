Set-Location $PSScriptRoot\mindguard
if (-not (Test-Path "app.py")) {
    Write-Error "mindguard\app.py not found."
    exit 1
}
streamlit run app.py
