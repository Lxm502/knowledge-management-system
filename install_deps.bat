@echo off

REM 安装 KMS 所需的依赖包
REM 请确保已经激活了虚拟环境

echo 开始安装 KMS 依赖包...
echo ===============================

pip install -r requirements.txt

if %errorlevel% equ 0 (
    echo ===============================
    echo 依赖包安装成功！
    echo 可以使用以下命令启动服务器：
    echo cd src
    echo python -m uvicorn kms.api.app:app --host 0.0.0.0 --port 8000
) else (
    echo ===============================
    echo 依赖包安装失败，请检查网络连接和 Python 环境。
)

pause