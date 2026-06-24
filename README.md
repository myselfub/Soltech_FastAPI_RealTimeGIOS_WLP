# Soltech_FastAPI_RealTimeGIOS_WLP
솔텍시스템-한국수자원공사 RealTimeGIOS 조정지수위예측 AI 연계 API Server, Python, FastAPI

pip install numpy pandas matplotlib scikit-learn tensorflow lightgbm

#pip install DBUtils pyodbc pythonnet schedule

pip install fastapi uvicorn

pip install pyinstaller

### 단일 exe파일로 용량이 약 430MB(model 폴더와 ini 파일은 별도 exe경로에 지정),
### dll은 파일 실행시 임시폴더를 생성해서 사용,
### 임시폴더를 구축해야되서 초반 실행이 느림
#pyinstaller --onefile --hidden-import "uvicorn.workers" --hidden-import "uvicorn.logging" --hidden-import "uvicorn.lifespan" --hidden-import "h11" --hidden-import "click" --hidden-import "asyncio" --hidden-import "tensorflow.python" --collect-all "tensorflow" --add-data "dll/IHUAPI.dll;dll" --add-data "dll/IHUAPI_32.dll;dll" --add-data "dll/Utilities.dll;dll" --add-data "dll/Utilities_32.dll;dll" --add-data "dll/Proficy.Historian.ClientAccess.API.dll;dll" --add-data "msvcp140.dll;." --add-data "vcruntime140.dll;." --add-data="icon.ico;." --icon="icon.ico" --name WLP main.py
#pyinstaller --onefile --hidden-import "uvicorn.workers" --hidden-import "uvicorn.logging" --hidden-import "uvicorn.lifespan" --hidden-import "h11" --hidden-import "click" --hidden-import "asyncio" --hidden-import "tensorflow.python" --collect-all "tensorflow" --add-data "msvcp140.dll;." --add-data "msvcp140_1.dll;." --add-data "vcruntime140.dll;." --add-data="icon.ico;." --icon="icon.ico" --name WLP main.py
pyinstaller --onefile --hidden-import "uvicorn.workers" --hidden-import "uvicorn.logging" --hidden-import "uvicorn.lifespan" --hidden-import "h11" --hidden-import "click" --hidden-import "asyncio" --collect-all "lightgbm" --add-data "msvcp140.dll;." --add-data "msvcp140_1.dll;." --add-data "vcruntime140.dll;." --add-data="icon.ico;." --icon="icon.ico" --name WLP main.py

### 디렉토리 구성으로 exe용량은 적으나 폴더까지 포함해야돼 용량이 약 2GB,
### dll폴더(히스토리안 DLL)와 Tensorflow DLL(exe와 같은 경로) model 폴더와 ini 파일은 별도 exe경로에 지정,
### 이미 압축이 해제된 상태라 속도면에서 훨씬 빠름
#pyinstaller --onedir --hidden-import "uvicorn.workers" --hidden-import "uvicorn.logging" --hidden-import "uvicorn.lifespan" --hidden-import "h11" --hidden-import "click" --hidden-import "asyncio" --hidden-import "tensorflow.python" --collect-all "tensorflow" --add-data="icon.ico;." --icon="icon.ico" --name WLP main.py
pyinstaller --onedir --hidden-import "uvicorn.workers" --hidden-import "uvicorn.logging" --hidden-import "uvicorn.lifespan" --hidden-import "h11" --hidden-import "click" --hidden-import "asyncio" --collect-all "lightgbm" --collect-binaries "lightgbm" --add-data="icon.ico;." --icon="icon.ico" --name WLP main.py

#pip install openvino==2025.3.0

#TODO
1. 서버 종료시 disconnect 추가