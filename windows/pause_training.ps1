# Pause before gaming or other GPU-heavy work. The trainer saves at the end of the current step, then exits;
# a running evaluation is stopped and redone on resume. Nothing restarts until you resume or log in again.
param([string]$Distro = "Ubuntu-24.04", [string]$RepoInWsl = "~/verilog-rl")
wsl.exe -d $Distro -- bash -lc "touch $RepoInWsl/runs/PAUSED; pkill -TERM -f 'scripts[.](grpo|sft)_train|scripts[.]eval_model|scripts[.]promote_best'"
Write-Host "Pause requested. It stops after the current step (usually under a few minutes)."
Write-Host "Resume with windows\resume_training.ps1, or it resumes at your next login."
