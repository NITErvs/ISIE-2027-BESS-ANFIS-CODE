@echo off
setlocal
cd /d "%~dp0"
title R10 - ANFIS sin temperatura ambiente (ablacion), 6 000 y 40 000 evaluaciones

if not exist "experiments2.py" (
    echo [ERROR] No encuentro experiments2.py aqui. Copia este archivo dentro de la carpeta isie2027_bess_anfis_code.
    pause
    exit /b 1
)
if not exist "queue_r10.json" (
    echo [ERROR] Falta queue_r10.json en esta carpeta.
    pause
    exit /b 1
)

REM ---- 1. Python
where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] No hay Python en el PATH. Instala Python 3.12 desde python.org marcando "Add python.exe to PATH" y vuelve a ejecutar.
    pause
    exit /b 1
)
python --version

REM ---- 2. Entorno virtual local (una sola vez)
if not exist ".venv\Scripts\python.exe" (
    echo Creando entorno virtual .venv ...
    python -m venv .venv
    if errorlevel 1 ( echo [ERROR] No pude crear el entorno virtual. & pause & exit /b 1 )
)
call ".venv\Scripts\activate.bat"
echo Entorno listo.

REM ---- 3. Paquetes (solo lo necesario para entrenar y probar)
echo Instalando paquetes (numpy, scipy, numba, pytest). Puede tardar 3 a 10 minutos, veras el progreso...
python -m pip install --upgrade pip
python -m pip install "numpy>=2.0" "scipy>=1.13" "numba>=0.60" "pytest>=8.0"
if errorlevel 1 (
    echo [ERROR] Fallo la instalacion de paquetes. Revisa la conexion a internet y la version de Python.
    pause
    exit /b 1
)

REM ---- 4. Prueba rapida antes de gastar horas
echo Ejecutando prueba rapida (la primera vez compila numba, tarda 1-2 minutos)...
python -m pytest -q tests\test_r4_changes12.py
if errorlevel 1 (
    echo [ERROR] La prueba rapida fallo. No lances la cola; copia el mensaje y envialo.
    pause
    exit /b 1
)

REM ---- 4b. Comprobar que el codigo es el de R8
python -c "import model2, warmstart, optim2, inspect; model2.cost_weight(1.0, 'tlw:1,8,5'); assert hasattr(warmstart, 'R3_DROOP_SEEDS'); assert 'vfrac' in inspect.signature(optim2.pso).parameters; import sim3, fastsim2; assert 'gain_cap' in inspect.signature(sim3.fitness_fn).parameters and fastsim2.NPRM == 42; assert hasattr(sim3, '_NOQR')"
if errorlevel 1 (
    echo [ERROR] los archivos no son los de R10. Copia todos los archivos del zip R10 en esta carpeta y vuelve a ejecutar.
    pause
    exit /b 1
)
if not exist "results\droop_s1.npz" (
    echo [ERROR] Falta results\droop_s1.npz: esta no es la carpeta donde corriste R4.
    pause
    exit /b 1
)

REM ---- 5. Cola
if not exist "results" mkdir "results"
if exist "queue.json" (
    if not exist "queue_v110_backup.json" copy /Y "queue.json" "queue_v110_backup.json" >nul
)
copy /Y "queue_r10.json" "queue.json" >nul
echo [%DATE% %TIME%] Inicio de la cola (20 trabajos: ANFIS sin temperatura ambiente; 10 con 6 000 evaluaciones y luego 10 con 40 000. En la maquina Ultra unos 85 min en total; en la laptop de 6 nucleos unas 10-12 h). Puedes interrumpir y volver a ejecutar: retoma donde quedo.
python -u experiments2.py >> "results\r10_queue.log" 2>&1
set "CODIGO=%ERRORLEVEL%"
if exist "queue_v110_backup.json" copy /Y "queue_v110_backup.json" "queue.json" >nul
echo [%DATE% %TIME%] Termino con codigo %CODIGO%.
pause
exit /b %CODIGO%
