# Run from a checkout with PowerShell 7 and uv.
$ErrorActionPreference = 'Stop'
$project = Split-Path $PSScriptRoot
Push-Location $project
try {
    $python = uv run --locked python -c 'import sys; print(sys.executable)'
    if ($LASTEXITCODE) { throw 'Could not locate the project interpreter' }
} finally { Pop-Location }
$workspace = [IO.Directory]::CreateTempSubdirectory('reproml-http-').FullName
$listener = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, 0)
$listener.Start()
$port = $listener.LocalEndpoint.Port
$listener.Stop()
$uri = "http://127.0.0.1:$port"
$oldEncoding = $env:PYTHONIOENCODING
$env:PYTHONIOENCODING = "utf-8"
$oldUri = $env:MLFLOW_TRACKING_URI
$env:MLFLOW_TRACKING_URI = $uri
function Start-Registry {
    $info = [Diagnostics.ProcessStartInfo]::new()
    $info.FileName = $python
    $info.Environment['_MLFLOW_SERVER_FILE_STORE'] = 'sqlite:///registry.db'
    $info.Environment['_MLFLOW_SERVER_ARTIFACT_ROOT'] = 'mlflow-artifacts:/'
    $info.Environment['_MLFLOW_SERVER_SERVE_ARTIFACTS'] = 'true'
    $info.Environment['_MLFLOW_SERVER_ARTIFACT_DESTINATION'] = './artifacts'
    $info.WorkingDirectory = $workspace
    $info.UseShellExecute = $false
    $info.CreateNoWindow = $true
    foreach ($arg in @('-m','uvicorn','mlflow.server.fastapi_app:app','--host','127.0.0.1','--port',"$port",'--workers','1')) {
        $info.ArgumentList.Add($arg)
    }
    $process = [Diagnostics.Process]::Start($info)
    try {
        foreach ($attempt in 1..90) {
            if ($process.HasExited) { throw "Registry exited with $($process.ExitCode)" }
            try {
                if ((Invoke-WebRequest "$uri/health" -TimeoutSec 2).StatusCode -eq 200) { return $process }
            } catch { Start-Sleep -Seconds 1 }
        }
        throw 'Registry startup timed out'
    } catch { Stop-Registry $process; throw }
}
function Stop-Registry($process) {
    if ($null -ne $process -and !$process.HasExited) { $process.Kill($true); $process.WaitForExit(); Start-Sleep -Seconds 2 }
}
function Get-Champion {
    (Invoke-RestMethod "$uri/api/2.0/mlflow/registered-models/alias?name=reproml-cancer&alias=champion").model_version.version
}
$server = $null
Push-Location $workspace
try {
    $server = Start-Registry
    & $python -m reproml.cli run --params (Join-Path $project 'params.toml')
    if ($LASTEXITCODE -ne 0 -or (Get-Champion) -ne '1') { throw 'First promotion failed' }
    Stop-Registry $server
    $server = Start-Registry
    if ((Get-Champion) -ne '1') { throw 'Alias lost after restart' }
    "Champion after restart: v1"
    "[train]`nn_estimators = 3`nmax_depth = 1`nseed = 7" | Set-Content weak.toml
    & $python -m reproml.cli train --params weak.toml
    if ($LASTEXITCODE -ne 0 -or (Get-Content metrics.json -Raw | ConvertFrom-Json).version -ne '2') { throw 'Second training failed' }
    $verdict = & $python -m reproml.cli gate
    $status = $LASTEXITCODE
    $verdict
    if ($status -ne 1 -or ($verdict -join ' ') -notmatch 'Promotion gate: REJECTED' -or (Get-Champion) -ne '1') { throw 'Rejection check failed' }
    "Champion after rejection: v1"
} finally {
    Stop-Registry $server
    Pop-Location
    $env:PYTHONIOENCODING = $oldEncoding
    $env:MLFLOW_TRACKING_URI = $oldUri
    $resolved = (Resolve-Path -LiteralPath $workspace).Path
    if ([IO.Path]::GetDirectoryName($resolved) -eq [IO.Path]::TrimEndingDirectorySeparator([IO.Path]::GetTempPath()) -and [IO.Path]::GetFileName($resolved).StartsWith('reproml-http-')) {
        Remove-Item -LiteralPath $resolved -Recurse -Force
    }
}
