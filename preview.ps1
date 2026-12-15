# Launch the simulation on this computer only.
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
$previousPath = $env:PYTHONPATH
try {
    if ((Test-Path -LiteralPath 'tmp/ui/streamlit') -and
        -not (Test-Path -LiteralPath '.venv/Lib/site-packages/streamlit')) {
        $env:PYTHONPATH = Join-Path $PSScriptRoot 'tmp/ui'
    }
    & .venv/Scripts/python.exe -m streamlit run app.py --server.address localhost --server.headless true
} finally {
    $env:PYTHONPATH = $previousPath
    Pop-Location
}
