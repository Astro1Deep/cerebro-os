param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ScriptArgs
)
$ErrorActionPreference = 'Stop'
$launcher = Get-Command py -CommandType Application -ErrorAction SilentlyContinue
if ($launcher) {
    & $launcher.Source -3 "$PSScriptRoot/install.py" @ScriptArgs
} else {
    $python = Get-Command python -CommandType Application
    & $python.Source "$PSScriptRoot/install.py" @ScriptArgs
}
exit $LASTEXITCODE
