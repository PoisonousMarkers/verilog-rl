# Shows the training queue: which jobs are done, waiting or running, live speed/VRAM, last log lines.
param([string]$Distro = "Ubuntu-24.04", [string]$RepoInWsl = "~/verilog-rl")
wsl.exe -d $Distro -- bash -lc "bash $RepoInWsl/scripts/status.sh"
