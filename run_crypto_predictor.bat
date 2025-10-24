@echo off
echo Starting Crypto Volatility Predictor Pro...
echo.
echo Access your app at:
echo - http://localhost:8502
echo - http://192.168.31.60:8502
echo.
streamlit run src/deployment/revolutionary_app.py --server.port 8502
pause

