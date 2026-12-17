# Run driver.
#   .\run.ps1 run  -Policy fifo  -Scenario base -Seed 0          # one run -> results\runs\<scenario>\
#   .\run.ps1 run  -Policy rr    -Scenario storm                 # one run, default seed 0
#   .\run.ps1 grid                                -Seeds 3      # full batch -> results\runs\<scenario>\
#   .\run.ps1 grid -Policy newfirst -Scenario N10 -Seeds 2        # filtered batch
#   .\run.ps1 grid -FirstSeed 5 -Seeds 25 -Jobs 4 -NoTicks -OutDir results/replications
#                                                                # extra replications, 4 JVMs in parallel
#   .\run.ps1 test                                               # framework invariants (SelfTest)
# Compiles first if needed, then runs each experiment in its own JVM.
param(
    [Parameter(Mandatory = $true)][ValidateSet("run", "grid", "test")][string]$Mode,
    [string]$Policy,
    [string]$Scenario,
    [int]$Seed = 0,
    [int]$Seeds = 3,
    [int]$FirstSeed = 0,
    [int]$Jobs = 1,
    [switch]$NoTicks,
    [string]$OutDir = "results/runs",
    [string]$TraceDir,
    [ValidateSet("", "CONSTANT", "TRACE")][string]$CapacityMode = "",
    [string]$CapacityDir,
    [double]$RateLimitFactor = -1,
    [ValidateSet("", "IDEAL", "IMPERFECT")][string]$ControlPlaneMode = "",
    [int]$TelemetryDelayTicks = -1,
    [int]$TelemetryLossPct = -1,
    [int]$GrantDelayTicks = -1,
    [int]$SwitchLagTicks = -1,
    [int]$SwitchLagPct = -1,
    [int]$EdgeBufferCapacity = -1,
    [double]$PacketTTLSeconds = -1,
    [switch]$CoupledStallMode,
    [double]$DcKneeFraction = -1
)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot

& "$PSScriptRoot\build.ps1"

$cp = (Join-Path $repo "sim\build\classes") + ";" + (Join-Path $repo "sim\build\vendor") + ";" + (
    (Get-ChildItem -Recurse -Path (Join-Path $repo "iFogSim2-vendor\jars") -Filter *.jar |
     ForEach-Object { $_.FullName }) -join ";")
$java = Join-Path $repo "tools\jdk-21.0.12.1+1\bin\java.exe"
if (-not (Test-Path $java) -and $env:JAVA_HOME) { $java = Join-Path $env:JAVA_HOME "bin\java.exe" }
if (-not (Test-Path $java)) { $java = (Get-Command java -ErrorAction Stop).Source }
# Default heap headroom: rho1.1 at 600 s generates ~633k unit objects; the JVM default
# (1/4 of physical RAM) overflows on small machines. Override with BACKFILL_JVM args if needed.
$jvm = @("-Xmx3g")  # Phase 3: trace episodes (clustered mega-app backlogs) OOM at 2g in-JVM multi-run SelfTest; override via BACKFILL_JVM
if ($env:BACKFILL_JVM) { $jvm = ($env:BACKFILL_JVM -split '\s+') }
if ($RateLimitFactor -ge 0) { $jvm += "-Dbackfill.rateLimitFactor=$RateLimitFactor" }
if ($TraceDir) { $jvm += "-Dbackfill.traceDir=$((Resolve-Path $TraceDir).Path)" }
if ($CapacityMode) { $jvm += "-Dbackfill.capacityMode=$CapacityMode" }
if ($CapacityDir) { $jvm += "-Dbackfill.capacityDir=$((Resolve-Path $CapacityDir).Path)" }
# Phase 4-Prep control-plane props (unset = legacy IDEAL defaults; forwarded by ExperimentRunner in grid mode)
$phase4Props = @()
if ($ControlPlaneMode) { $phase4Props += "-Dbackfill.controlPlaneMode=$ControlPlaneMode" }
if ($TelemetryDelayTicks -ge 0) { $phase4Props += "-Dbackfill.telemetryDelayTicks=$TelemetryDelayTicks" }
if ($TelemetryLossPct -ge 0) { $phase4Props += "-Dbackfill.telemetryLossPct=$TelemetryLossPct" }
if ($GrantDelayTicks -ge 0) { $phase4Props += "-Dbackfill.grantDelayTicks=$GrantDelayTicks" }
if ($SwitchLagTicks -ge 0) { $phase4Props += "-Dbackfill.switchLagTicks=$SwitchLagTicks" }
if ($SwitchLagPct -ge 0) { $phase4Props += "-Dbackfill.switchLagPct=$SwitchLagPct" }
if ($EdgeBufferCapacity -ge 0) { $phase4Props += "-Dbackfill.edgeBufferCapacity=$EdgeBufferCapacity" }
if ($PacketTTLSeconds -ge 0) { $phase4Props += "-Dbackfill.packetTTLSeconds=$PacketTTLSeconds" }
if ($CoupledStallMode) { $phase4Props += "-Dbackfill.coupledStallMode=true" }
if ($DcKneeFraction -ge 0) { $phase4Props += "-Dbackfill.dcKneeFraction=$DcKneeFraction" }
$jvm += $phase4Props

Push-Location $repo
try {
    if ($Mode -eq "run") {
        if (-not $Scenario) { $Scenario = "base" }
        # Same layout as the grid: results/runs/<scenario>/run_<scenario>_s<seed>_<policy>.csv
        # TraceDir travels as -Dbackfill.traceDir (set above): PowerShell drops empty-string args,
        # so a positional placeholder would shift arguments. Direct java parity runs may use arg6.
        & $java @jvm -cp $cp backfill.run.RunMain $Policy $Scenario $Seed (Join-Path $OutDir $Scenario)
        if ($LASTEXITCODE -ne 0) { throw "run failed: $Policy $Scenario $Seed" }
    } elseif ($Mode -eq "test") {
        & $java @jvm -cp $cp backfill.run.SelfTest
        if ($LASTEXITCODE -ne 0) { throw "self-test FAILED" }
    } else {
        $preProps = @()
        if ($CapacityMode) { $preProps += "-Dbackfill.capacityMode=$CapacityMode" }
        if ($CapacityDir) { $preProps += "-Dbackfill.capacityDir=$((Resolve-Path $CapacityDir).Path)" }
        $preProps += $phase4Props
        $argList = @("-Xmx2g") + $preProps + @("-Dbackfill.firstSeed=$FirstSeed", "-Dbackfill.jobs=$Jobs",
                     "-Dbackfill.ticks=$(-not $NoTicks)", "-cp", $cp, "backfill.run.ExperimentRunner", $OutDir, "$Seeds")
        # ExperimentRunner arg[2] = onlyPolicy, arg[3] = onlyScenario ("all" = no filter)
        if ($Policy -or $Scenario) { $argList += $(if ($Policy) { $Policy } else { "all" }) }
        if ($Scenario) { $argList += $Scenario }
        & $java @argList
        if ($LASTEXITCODE -ne 0) { throw "grid run failed" }
    }
} finally {
    Pop-Location
}
