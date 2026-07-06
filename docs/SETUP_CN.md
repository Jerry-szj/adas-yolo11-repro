# 中文部署教程

本文档从零开始说明如何在 Windows / Ubuntu + Conda 环境中运行这个 YOLO11 ADAS 前向碰撞预警项目。

## 1. 准备项目文件

项目目录应类似下面这样：

```text
adas-yolo11-repro/
├── src/adas_fcw.py
├── models/best2.pt
├── data/test2.mp4
├── assets/xiaoyi2.MP3
├── requirements.txt
├── run.ps1
├── run.bat
└── run.sh
```

必要文件：

- `models/best2.pt`：YOLO11 自训练模型权重。
- `data/test2.mp4`：测试视频。这个文件较大，GitHub 普通仓库不适合直接提交，建议用 Git LFS 或网盘链接。
- `assets/xiaoyi2.MP3`：碰撞预警提示音，可选；没有这个文件也能运行，只是不播放声音。

## 2. Windows 和 Ubuntu 的主要区别

Windows 和 Ubuntu 运行同一个 Python 程序，但命令写法有几个地方不一样：

- Windows 路径一般写 `.\src\adas_fcw.py`，Ubuntu/Linux 必须写 `./src/adas_fcw.py` 或 `src/adas_fcw.py`。
- Windows 运行脚本用 `run.ps1` 或 `run.bat`，Ubuntu/Linux 用 `run.sh`。
- Ubuntu 上 OpenCV 可能需要额外安装系统库，例如 `libgl1`、`libglib2.0-0`、`ffmpeg`。
- 如果 Ubuntu 是无桌面服务器，OpenCV 的窗口显示会失败，需要接显示器、开启 X11 转发，或者改代码保存输出视频。

## 3. Windows 快速部署

如果电脑里已经有 `yolov11` 环境，优先用这个，最快：

```powershell
cd C:\Users\Jerry\Desktop\yolov11v2\adas-yolo11-repro
conda activate yolov11
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
.\run.ps1
```

如果 PowerShell 阻止运行脚本，可以改用：

```powershell
python .\src\adas_fcw.py
```

## 4. Ubuntu 快速部署

进入项目目录：

```bash
cd ~/adas-yolo11-repro
```

安装 OpenCV 在 Ubuntu 上常用的系统依赖：

```bash
sudo apt update
sudo apt install -y libgl1 libglib2.0-0 ffmpeg libsm6 libxext6
```

创建并激活 Conda 环境：

```bash
conda create -n adas-yolo11 python=3.9 -y
conda activate adas-yolo11
```

如果是 RTX 2080 Ti，优先安装 CUDA 11.8 版本 PyTorch：

```bash
pip install torch torchvision --index-url https://mirrors.tuna.tsinghua.edu.cn/pytorch-wheels/cu118
```

如果只是想先跑通，或者没有 NVIDIA 显卡，安装 CPU 版本：

```bash
pip install torch torchvision --index-url https://mirrors.tuna.tsinghua.edu.cn/pytorch-wheels/cpu
```

安装项目依赖：

```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

运行：

```bash
bash ./run.sh
```

如果想直接执行 `./run.sh`，先添加执行权限：

```bash
chmod +x run.sh
./run.sh
```

也可以直接运行：

```bash
python ./src/adas_fcw.py
```

注意：Ubuntu 下不要写 `python .\src\adas_fcw.py`，反斜杠会被 shell 当作转义字符，导致路径变成 `.srcadas_fcw.py`。

## 5. 通用：从零创建 Conda 环境

建议使用 Python 3.9：

```bash
conda create -n adas-yolo11 python=3.9 -y
conda activate adas-yolo11
```

### 5.1 安装 PyTorch

如果只是想先跑通，CPU 版本最稳：

```bash
pip install torch torchvision --index-url https://mirrors.tuna.tsinghua.edu.cn/pytorch-wheels/cpu
```

如果你有 NVIDIA 显卡，建议安装 CUDA 版本。RTX 2080 Ti 通常优先试 CUDA 11.8 版本，兼容性更稳：

```bash
pip install torch torchvision --index-url https://mirrors.tuna.tsinghua.edu.cn/pytorch-wheels/cu118
```

如果显卡驱动较新，也可以试 CUDA 12.1 版本：

```bash
pip install torch torchvision --index-url https://mirrors.tuna.tsinghua.edu.cn/pytorch-wheels/cu121
```

如果镜像源临时不可用，再换回 PyTorch 官方源：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

安装后检查：

```bash
python -c "import torch; print(torch.__version__); print('cuda:', torch.cuda.is_available())"
```

输出 `cuda: True` 表示会使用 GPU；否则会用 CPU，速度会慢一些但可以运行。

### 5.2 安装项目依赖

国内网络建议用清华源：

```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

如果清华源临时不可用，可以换阿里源：

```bash
pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/
```

或者用官方源：

```bash
pip install -r requirements.txt
```

### 5.3 可选：永久配置下载源

如果你经常需要安装 Python 包，可以永久设置 pip 源：

```bash
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
pip config set global.trusted-host pypi.tuna.tsinghua.edu.cn
```

之后安装依赖可以直接写：

```bash
pip install -r requirements.txt
```

如果 conda 创建环境很慢，也可以配置 conda 镜像源：

```powershell
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main/
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/r/
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/msys2/
conda config --set show_channel_urls yes
```

本项目的主要依赖建议仍然用 pip 安装，因为 `ultralytics` 用 pip 更直接。

## 6. 运行项目

### 6.1 Windows

```powershell
cd C:\Users\Jerry\Desktop\yolov11v2\adas-yolo11-repro
conda activate adas-yolo11
```

运行：

```powershell
.\run.ps1
```

也可以直接运行：

```powershell
python .\src\adas_fcw.py
```

### 6.2 Ubuntu/Linux

进入项目目录：

```bash
cd ~/adas-yolo11-repro
conda activate adas-yolo11
```

运行：

```bash
bash ./run.sh
```

如果想直接执行 `./run.sh`，先添加执行权限：

```bash
chmod +x run.sh
./run.sh
```

也可以直接运行：

```bash
python ./src/adas_fcw.py
```

程序打开 OpenCV 窗口后：

- 按 `q` 退出。
- 按 `r` 重置缩放。
- 鼠标滚轮可以缩放显示窗口。

## 7. 文件路径说明

默认路径在 `src/adas_fcw.py` 的 `Config` 类里：

```python
VIDEO_PATH = str(PROJECT_ROOT / "data" / "test2.mp4")
MODEL_PATH = str(PROJECT_ROOT / "models" / "best2.pt")
AUDIO_PATH = str(PROJECT_ROOT / "assets" / "xiaoyi2.MP3")
```

如果你想换测试视频，把新视频放到 `data/` 里，然后改 `VIDEO_PATH` 对应的文件名即可。

## 8. GitHub 上传建议

`best2.pt` 约 5.5 MB，可以直接提交到 GitHub。

`test2.mp4` 约 289 MB，超过 GitHub 普通文件限制，不建议直接提交。推荐三种方式：

- 使用 Git LFS 管理视频文件。
- 把视频上传到 GitHub Release。
- 把视频放到网盘，在 README 里提供下载链接。

如果使用 Git LFS：

```powershell
git lfs install
git lfs track "data/*.mp4"
git add .gitattributes data/test2.mp4
git commit -m "add demo video with git lfs"
```

## 9. 常见问题

### ModuleNotFoundError: No module named 'ultralytics'

说明依赖没安装成功，重新执行：

```powershell
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### FileNotFoundError: 模型文件不存在

确认模型在：

```text
models/best2.pt
```

### FileNotFoundError: 视频文件不存在

确认视频在：

```text
data/test2.mp4
```

### OpenCV 窗口打不开

这个项目需要桌面图形界面，不适合直接在无 GUI 的服务器终端运行。如果要部署到服务器，需要改成保存输出视频或做 Web 可视化。

Ubuntu 上如果报 `libGL.so.1` 或 OpenCV 相关动态库错误，先安装：

```bash
sudo apt update
sudo apt install -y libgl1 libglib2.0-0 ffmpeg libsm6 libxext6
```

### Ubuntu 提示找不到 `.srcadas_fcw.py`

这是因为用了 Windows 路径写法：

```bash
python .\src\adas_fcw.py
```

Ubuntu/Linux 应改成：

```bash
python ./src/adas_fcw.py
```

### 运行很慢

先检查是否用了 GPU：

```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

如果输出 `False`，说明当前是 CPU 推理，速度会明显慢。可以安装 CUDA 版本 PyTorch，或者先用较短视频测试。
