@echo off
echo Starting Facial Attendance Streamlit App...
cd /d %~dp0
streamlit run main_app.py
pause