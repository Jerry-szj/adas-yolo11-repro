# YOLO11 ADAS Forward Collision Warning Demo

这是一个基于 Ultralytics YOLO11 的 ADAS 前向碰撞预警演示项目。程序会读取行车视频，检测前方车辆和车道区域，并基于目标框高度变化估计 TTC（Time To Collision）。

<img width="1280" height="729" alt="image" src="https://github.com/user-attachments/assets/62798b2b-3547-4ad0-a087-d6928b90145d" />


完整中文部署教程见：[`docs/SETUP_CN.md`](docs/SETUP_CN.md)

## Project Structure

```text
adas-yolo11-repro/
├── src/
│   └── adas_fcw.py
├── models/
│   └── best2.pt
├── data/
│   └── test2.mp4
├── assets/
│   └── xiaoyi2.MP3
├── docs/
│   └── training_results/
│       ├── args.yaml
│       └── results.csv
├── requirements.txt
├── run.ps1
├── run.bat
└── run.sh
```

## Required Files

The script expects these files:

- `models/best2.pt`: trained YOLO11 model weights.
- `data/test2.mp4`: demo driving video.
- `assets/xiaoyi2.MP3`: optional collision warning sound.

`test2.mp4` is large, so it is ignored by `.gitignore` by default. If you want to publish the demo video on GitHub, use Git LFS or provide a download link in this README.

## Environment Setup

Windows fast setup with an existing conda environment:

```powershell
cd C:\Users\Jerry\Desktop\yolov11v2\adas-yolo11-repro
conda activate yolov11
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

Or create a new environment:

```powershell
conda create -n adas-yolo11 python=3.9 -y
conda activate adas-yolo11
pip install torch torchvision --index-url https://mirrors.tuna.tsinghua.edu.cn/pytorch-wheels/cpu
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

Ubuntu fast setup:

```bash
cd ~/adas-yolo11-repro
conda create -n adas-yolo11 python=3.9 -y
conda activate adas-yolo11
sudo apt update
sudo apt install -y libgl1 libglib2.0-0 ffmpeg libsm6 libxext6
pip install torch torchvision --index-url https://mirrors.tuna.tsinghua.edu.cn/pytorch-wheels/cu118
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## Run

On Windows PowerShell:

```powershell
.\run.ps1
```

Or run Python directly:

```powershell
python .\src\adas_fcw.py
```

On Ubuntu/Linux:

```bash
bash ./run.sh
```

Or run Python directly:

```bash
python ./src/adas_fcw.py
```

Controls:

- Press `q` to quit.
- Press `r` to reset display zoom.
- Use the mouse wheel in the integrated display window to zoom.

## Notes

- The demo uses CPU if CUDA PyTorch is not installed.
- The video path, model path, and audio path are configured near the top of `src/adas_fcw.py` in the `Config` class.
- The original Ultralytics source tree is not included here. Install `ultralytics` from `requirements.txt` for a cleaner and smaller GitHub repository.
