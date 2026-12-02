@echo off
set PYTHONUNBUFFERED=1
cd /d C:\Users\HP\faceid
"C:\Users\HP\AppData\Local\Programs\Python\Python312\python.exe" -m faceid strong --gallery galleries/buffalo_l_active.npz --host 0.0.0.0 --port 6162 --no-rtsp >> "C:\Users\HP\AppData\Local\Temp\opencode\faceid-task.log" 2>&1
