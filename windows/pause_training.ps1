# Pause before gaming or other GPU-heavy work. Training saves at the end of the current step, then exits.
param([string]$Distro = "Ubuntu-24.04")
wsl.exe -d $Distro -- pkill -TERM -f "scripts.grpo_train"
Write-Host "Pause requested. It stops after the current step (usually under a few minutes)."
Write-Host "Resume with windows\resume_training.ps1, or it resumes at your next login."
