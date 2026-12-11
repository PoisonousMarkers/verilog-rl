# Registers a Task Scheduler task that resumes training in WSL a few minutes after you log in.
# Run once from PowerShell:  powershell -ExecutionPolicy Bypass -File windows\install_autostart.ps1
param(
  [string]$Distro = "Ubuntu-24.04",
  [string]$User = "vrl",          # non-root Linux user that owns ~/verilog-rl
  [string]$RepoInWsl = "~/verilog-rl",
  [int]$DelayMinutes = 3
)
# "resume" clears a pause left by pause_training.ps1, so every login picks the queue up again.
$cmd = "wsl.exe -d $Distro -u $User -- bash -lc 'bash $RepoInWsl/scripts/run_training.sh resume'"
$action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument "-NoProfile -WindowStyle Hidden -Command $cmd"
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$trigger.Delay = "PT${DelayMinutes}M"
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
  -ExecutionTimeLimit ([TimeSpan]::Zero) -Priority 7 -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName "VerilogRL-Train" -Action $action -Trigger $trigger -Settings $settings `
  -Description "Resume the verilog-rl training queue in WSL at login" -Force | Out-Null
Write-Host "Installed. Training resumes $DelayMinutes min after each login. Start now with windows\resume_training.ps1"
