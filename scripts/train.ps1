param(
    [string]$Config = "$PSScriptRoot\..\config.yaml"
)

$env:PYTHONPATH = "$PSScriptRoot\..\src"
python -m speech_digit_recognition.train --config $Config
