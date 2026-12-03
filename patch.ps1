param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ScriptArgs
)
$ErrorActionPreference = 'Stop'
$launcher = Get-Command py -CommandType Application -ErrorAction SilentlyContinue
if ($launcher) {
    & $launcher.Source -3 "$PSScriptRoot/patch.py" @ScriptArgs
} else {
    $python = Get-Command python -CommandType Application
    & $python.Source "$PSScriptRoot/patch.py" @ScriptArgs
}
exit $LASTEXITCODE
