param(
    [Parameter(Mandatory = $true)]
    [string]$Checkpoint,

    [Parameter(Mandatory = $true)]
    [string]$Audio,

    [string]$Config = "$PSScriptRoot\..\config.yaml"
)

$env:PYTHONPATH = "$PSScriptRoot\..\src"
python -m speech_digit_recognition.infer --config $Config --checkpoint $Checkpoint --audio $Audio
