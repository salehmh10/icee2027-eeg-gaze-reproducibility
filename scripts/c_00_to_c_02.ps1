# Manually invoked foreground queue. Stops after C2; never starts C3 or Route 4.
# Prepared by text editing only. No downloads/training were run during authoring.
[CmdletBinding()]
param(
    [switch]$ManualRun,
    [ValidateRange(0, 86400)][int]$CoolingSeconds = 300,
    [switch]$RestartEmpty
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
if (-not $ManualRun) {
    throw 'Pass -ManualRun to explicitly start C0-C2, including the initial pretrained-weight download.'
}

$routeProject = Split-Path -Parent $PSScriptRoot
$routePython = Join-Path $routeProject '.venv\Scripts\python.exe'
$routeConfigPath = Join-Path $routeProject 'configs\research_route1.json'
if (-not (Test-Path -LiteralPath $routePython -PathType Leaf)) {
    throw "Project Python was not found: $routePython"
}
$routeConfig = Get-Content -LiteralPath $routeConfigPath -Raw -Encoding UTF8 | ConvertFrom-Json
if ($routeConfig.route -ne 'route1') { throw 'Unexpected route configuration.' }

function Invoke-RoutePython {
    param([Parameter(Mandatory = $true)][string[]]$CommandArgs)
    & $routePython -u @CommandArgs
    $routeExitCode = $LASTEXITCODE
    if ($routeExitCode -ne 0) {
        throw "Command failed or was interrupted (exit $routeExitCode). Queue stopped: $($CommandArgs[0])"
    }
}

function Read-RunStatus {
    param([string]$RecordPath)
    if (-not (Test-Path -LiteralPath $RecordPath -PathType Leaf)) { return $null }
    return (Get-Content -LiteralPath $RecordPath -Raw -Encoding UTF8 | ConvertFrom-Json)
}

$routeQueueDirectory = Join-Path $routeProject 'artifacts\research_routes_v1\route1\queue_logs'
$routeQueueLock = $null
$routeTranscriptStarted = $false
$routePreviousUnbuffered = $env:PYTHONUNBUFFERED
Push-Location -LiteralPath $routeProject
try {
    New-Item -ItemType Directory -Path $routeQueueDirectory -Force | Out-Null
    $routeQueueLock = [System.IO.File]::Open(
        (Join-Path $routeQueueDirectory 'c0_c2.lock'),
        [System.IO.FileMode]::OpenOrCreate,
        [System.IO.FileAccess]::ReadWrite,
        [System.IO.FileShare]::None
    )
    $routeLogName = 'c0_c2_' + [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffffffZ') + '.log'
    Start-Transcript -LiteralPath (Join-Path $routeQueueDirectory $routeLogName) | Out-Null
    $routeTranscriptStarted = $true
    $env:PYTHONUNBUFFERED = '1'

    Write-Host 'C0: prepare metadata and obtain/register the two pinned pretrained asset files.' -ForegroundColor Cyan
    Invoke-RoutePython -CommandArgs @('scripts\r1_01_prepare.py', '--manual-run')
    Invoke-RoutePython -CommandArgs @('scripts\research_routes_fetch_assets.py', '--manual-run')
    $routeAssetPath = Join-Path $routeProject $routeConfig.asset_dir
    $routeOrigin = Get-Content -LiteralPath (Join-Path $routeAssetPath 'download_provenance.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($routeOrigin.status -ne 'verified' -or $routeOrigin.upstream_revision -notmatch '^[0-9a-f]{40}$') {
        throw 'Asset download did not produce verified, pinned provenance. Queue stopped.'
    }
    Invoke-RoutePython -CommandArgs @(
        'scripts\r1_01_prepare.py', '--manual-run', '--register-assets',
        '--asset-revision', $routeOrigin.upstream_revision
    )

    # Short synthetic checks include the separate FP32 paper configuration.
    # These do not read EEG/gaze and do not contribute trained model results.
    $routeChecks = @(
        [pscustomobject]@{ Experiment = 'sf_control'; Profile = 'screen' },
        [pscustomobject]@{ Experiment = 'eegvit_pretrained'; Profile = 'screen' },
        [pscustomobject]@{ Experiment = 'tcnet_pretrained'; Profile = 'screen' },
        [pscustomobject]@{ Experiment = 'eegvit_pretrained'; Profile = 'paper' }
    )
    foreach ($routeCheck in $routeChecks) {
        Write-Host "C0: synthetic GPU check - $($routeCheck.Experiment) / $($routeCheck.Profile)" -ForegroundColor Cyan
        Invoke-RoutePython -CommandArgs @(
            'scripts\research_routes_preflight.py', '--manual-run', '--route', 'route1',
            '--experiment', $routeCheck.Experiment, '--profile', $routeCheck.Profile
        )
    }

    $routeJobs = @()
    foreach ($routeSeed in $routeConfig.profiles.screen.seeds) {
        $routeJobs += [pscustomobject]@{
            Label = 'C1'; Script = 'scripts\r1_02_baseline.py'; Profile = 'screen';
            Experiment = 'sf_control'; Seed = [int]$routeSeed
        }
    }
    foreach ($routeExperiment in $routeConfig.paper_experiments) {
        foreach ($routeSeed in $routeConfig.profiles.paper.seeds) {
            $routeJobs += [pscustomobject]@{
                Label = 'C2'; Script = 'scripts\r1_03_models.py'; Profile = 'paper';
                Experiment = [string]$routeExperiment; Seed = [int]$routeSeed
            }
        }
    }
    foreach ($routeProperty in $routeConfig.experiments.PSObject.Properties) {
        if ($routeProperty.Value.stage -ne 3) { continue }
        foreach ($routeSeed in $routeConfig.profiles.screen.seeds) {
            $routeJobs += [pscustomobject]@{
                Label = 'C2'; Script = 'scripts\r1_03_models.py'; Profile = 'screen';
                Experiment = [string]$routeProperty.Name; Seed = [int]$routeSeed
            }
        }
    }
    if ($routeJobs.Count -ne 10) { throw 'Expected exactly ten registered C1-C2 training runs.' }

    $routePreviousEnd = $null
    $routePosition = 0
    foreach ($routeJob in $routeJobs) {
        $routePosition++
        $routeRelativeRecord = 'artifacts\research_routes_v1\route1\runs\' + $routeJob.Profile + '\' + $routeJob.Experiment + '\seed_' + $routeJob.Seed + '\run.json'
        $routeRecordPath = Join-Path $routeProject $routeRelativeRecord
        $routeBefore = Read-RunStatus -RecordPath $routeRecordPath
        $routeWasComplete = ($null -ne $routeBefore -and $routeBefore.status -eq 'completed')

        # One global timer includes the C1 -> C2 boundary. On restart, completed
        # run timestamps also count toward the required rest. Skips do not add a break.
        if (-not $routeWasComplete -and $null -ne $routePreviousEnd -and $CoolingSeconds -gt 0) {
            $routeRestRemaining = [int][Math]::Ceiling($CoolingSeconds - ([DateTime]::UtcNow - $routePreviousEnd).TotalSeconds)
            if ($routeRestRemaining -gt 0) {
                Write-Host "Cooling break: $routeRestRemaining seconds. Ctrl+C stops the whole queue." -ForegroundColor Yellow
                Start-Sleep -Seconds $routeRestRemaining
            }
        }
        Write-Host "$($routeJob.Label) [$routePosition/10]: $($routeJob.Experiment) / $($routeJob.Profile) / seed $($routeJob.Seed)" -ForegroundColor Green
        $routeArguments = @(
            $routeJob.Script, '--manual-run', '--profile', $routeJob.Profile,
            '--experiment', $routeJob.Experiment, '--seed', [string]$routeJob.Seed,
            '--resume', 'auto'
        )
        if ($RestartEmpty) { $routeArguments += '--restart-empty' }
        # Each child independently validates completed evidence and skips it,
        # or resumes an interrupted run from the last complete epoch.
        Invoke-RoutePython -CommandArgs $routeArguments
        $routeAfter = Read-RunStatus -RecordPath $routeRecordPath
        if ($null -eq $routeAfter -or $routeAfter.status -ne 'completed') {
            throw 'Child did not record successful completion. Queue stopped.'
        }
        $routeFinishedAt = (Get-Item -LiteralPath $routeRecordPath).LastWriteTimeUtc
        if ($null -eq $routePreviousEnd -or $routeFinishedAt -gt $routePreviousEnd) {
            $routePreviousEnd = $routeFinishedAt
        }
    }
    Write-Host 'C0-C2 complete. Ten training runs verified. Stopped before C3; test data remain sealed.' -ForegroundColor Green
}
catch {
    Write-Host ('C0-C2 stopped: ' + $_.Exception.Message) -ForegroundColor Red
    throw
}
finally {
    $env:PYTHONUNBUFFERED = $routePreviousUnbuffered
    if ($routeTranscriptStarted) { Stop-Transcript | Out-Null }
    if ($null -ne $routeQueueLock) { $routeQueueLock.Dispose() }
    Pop-Location
}
