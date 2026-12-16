# ds41-split-parent.ps1 -Mode check|run|stop [-Config json]: the PC (gazebo, RTX 5080) half of the DS4.1-1214 IQ3_XXS
# layer split over the network (2026-12-16). llm-server's llama-swap runs start-ds41-split.sh, which calls this over ssh:
#   check  exit 0 when the PC can take the later part: the 5080 holds < 1 GiB, ComfyUI (port 8188) does not listen,
#          no llama-server / basalt runs (the PC's llama-swap), free RAM >= 85 GB, the serve port is free. Else exit 3.
#   run    check, then serve_ds41.py (the master: server, DSpark, head, layers 27-39, vision) under guard.py (stops the
#          tree when free RAM < 15 GB), and watch: when ComfyUI starts listening or the PC's llama-swap loads a model,
#          the serve is stopped (exit 4) - the PC is the user's first; llm-server then answers alone.
#          Exits with the serve's code when it ends by itself.
#   stop   stops what run started (the guard's process tree), by the PIDs run wrote.
# The serve listens on 127.0.0.1 only; llm-server reaches it through the ssh session's -L forward.
param([ValidateSet("check", "run", "stop")][string]$Mode = "check",
      [string]$Config = "C:\LLM\xolotl-1216-win\tools\v41\serve\strata-ds41-1214-iq3xxs-split-pc.json")
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))   # the worktree
$PY = "C:\Users\masah\AppData\Local\Programs\Python\Python313\python.exe"
$Home2 = "C:\LLM\ds41-split"; $Logs = "$Home2\logs"; $PidFile = "$Home2\pids.txt"
New-Item -ItemType Directory -Force $Logs | Out-Null
$cfg = Get-Content -Raw -Encoding utf8 $Config | ConvertFrom-Json
$Port = [int]$cfg.port
function Note($s) { $l = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') [$Mode] $s"; Add-Content "$Logs\parent.txt" $l -Encoding utf8; Write-Output $l }
function FreeGB { [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 1) }
function VramMiB { [int](nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits) }
function Listens($p) { [bool](Get-NetTCPConnection -State Listen -LocalPort $p -ErrorAction SilentlyContinue) }
function OtherGpuUser { Get-Process -Name llama-server, basalt -ErrorAction SilentlyContinue | Select-Object -First 1 }

function Busy([bool]$ours) {
  # the reason the PC cannot (or can no longer) take the later part, or "" when it can
  if (Listens 8188) { return "ComfyUI listens on 8188" }
  $o = OtherGpuUser; if ($o) { return "$($o.Name) runs (pid $($o.Id))" }
  if (-not $ours) {
    $v = VramMiB; if ($v -ge 1024) { return "5080 holds $v MiB" }
    $f = FreeGB; if ($f -lt 85) { return "free RAM $f GB < 85" }
    if (Listens $Port) { return "port $Port busy" }
  }
  return ""
}

function StopTree {
  if (-not (Test-Path $PidFile)) { Note "nothing to stop"; return }
  $ids = (Get-Content $PidFile) -split "\s+" | Where-Object { $_ } | ForEach-Object { [int]$_ }
  $g = $ids[0]
  # the serve (python under the guard) first, so the engine exits on its stdin closing; then the tree by force
  $sp = (Get-CimInstance Win32_Process -Filter "ParentProcessId=$g" | Where-Object Name -eq "python.exe" | Select-Object -First 1).ProcessId
  $ep = if ($sp) { (Get-CimInstance Win32_Process -Filter "ParentProcessId=$sp" | Where-Object Name -eq "ds41_generate.exe" | Select-Object -First 1).ProcessId }
  if ($sp) { Stop-Process -Id $sp -Force -ErrorAction SilentlyContinue }
  for ($i = 0; $i -lt 30; $i++) { if (-not $ep -or -not (Get-Process -Id $ep -ErrorAction SilentlyContinue)) { break }; Start-Sleep 1 }
  if (Get-Process -Id $g -ErrorAction SilentlyContinue) { & taskkill.exe /PID $g /T /F 2>&1 | Out-Null }
  if ($ep -and (Get-Process -Id $ep -ErrorAction SilentlyContinue)) { Stop-Process -Id $ep -Force -ErrorAction SilentlyContinue }
  Remove-Item $PidFile -ErrorAction SilentlyContinue
  Start-Sleep 2
  Note "stopped (guard $g, serve $sp, engine $ep); VRAM $(VramMiB) MiB, free RAM $(FreeGB) GB"
}

if ($Mode -eq "stop") { StopTree; exit 0 }

$why = Busy $false
if ($why) { Note "busy: $why"; exit 3 }
if ($Mode -eq "check") { Note "free: VRAM $(VramMiB) MiB, free RAM $(FreeGB) GB"; exit 0 }

# run
if (Test-Path $PidFile) { Note "a previous run's pids remain: stopping them"; StopTree }
$g = Start-Process -FilePath $PY -ArgumentList @("$Home2\guard.py", "--min-free-gb", "15", "--interval", "2", "--log", "$Logs\guard.txt", "--",
      $PY, "-X", "utf8", "$Root\tools\v41\serve\serve_ds41.py", "--engine", "strata", "--config", $Config, "--host", "127.0.0.1", "--port", "$Port") `
      -WorkingDirectory $Root -RedirectStandardOutput "$Logs\serve.out" -RedirectStandardError "$Logs\serve.err" -WindowStyle Hidden -PassThru
Set-Content $PidFile "$($g.Id)"
Note "started: guard pid $($g.Id), serve on 127.0.0.1:$Port"
$ready = $false
while ($true) {
  Start-Sleep -Seconds 3
  if ($g.HasExited) { Note "serve tree exited ($($g.ExitCode))"; Remove-Item $PidFile -ErrorAction SilentlyContinue; exit 1 }
  if (-not $ready -and (Listens $Port)) { $ready = $true; Note "listening; VRAM $(VramMiB) MiB, free RAM $(FreeGB) GB" }
  $why = Busy $true
  if ($why) { Note "yield: $why"; StopTree; exit 4 }
}
