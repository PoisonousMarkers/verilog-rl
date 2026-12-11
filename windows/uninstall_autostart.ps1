Unregister-ScheduledTask -TaskName "VerilogRL-Train" -Confirm:$false -ErrorAction SilentlyContinue
Unregister-ScheduledTask -TaskName "VerilogRL-Poll" -Confirm:$false -ErrorAction SilentlyContinue
Write-Host "Autostart removed (login task and 30-minute poll)."
