# Registers a Task Scheduler task that resumes training in WSL a few minutes after you log in.
# Run once from PowerShell:  powershell -ExecutionPolicy Bypass -File windows\install_autostart.ps1
param(
  [string]$Distro = "Ubuntu-24.04",
  [string]$RepoInWsl = "~/verilog-rl",
  [int]$DelayMinutes = 3
)
$cmd = "wsl.exe -d $Distro -- bash -lc 'bash $RepoInWsl/scripts/run_training.sh'"
$action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument "-NoProfile -WindowStyle Hidden -Command $cmd"
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$trigger.Delay = "PT${DelayMinutes}M"
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
  -ExecutionTimeLimit ([TimeSpan]::Zero) -Priority 7 -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName "VerilogRL-Train" -Action $action -Trigger $trigger -Settings $settings `
  -Description "Resume verilog-rl GRPO training in WSL at login" -Force | Out-Null
Write-Host "Installed. Training resumes $DelayMinutes min after each login. Start now with windows\resume_training.ps1"
