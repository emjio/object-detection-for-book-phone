@echo off
chcp 65001 >nul
echo ========================================
echo 干净训练环境启动器
echo ========================================

echo 1. 检查Python环境...
python --version
if errorlevel 1 (
    echo 错误: Python未安装或不在PATH中
    pause
    exit /b 1
)

echo.
echo 2. 检查CUDA可用性...
python -c "import torch; print(f'PyTorch版本: {torch.__version__}'); print(f'CUDA可用: {torch.cuda.is_available()}')"
if errorlevel 1 (
    echo 错误: PyTorch安装有问题
    pause
    exit /b 1
)

echo.
echo 3. 清理GPU内存...
python -c "import torch; torch.cuda.empty_cache(); print('GPU缓存已清理')"

echo.
echo 4. 检查GPU内存状态...
python -c "import torch; print(f'已分配内存: {torch.cuda.memory_allocated()/1024**3:.2f} GB'); print(f'已保留内存: {torch.cuda.memory_reserved()/1024**3:.2f} GB')"

echo.
echo 5. 开始训练测试...
echo ========================================
python train_best_v4.py

echo.
echo ========================================
echo 训练完成
echo ========================================
pause