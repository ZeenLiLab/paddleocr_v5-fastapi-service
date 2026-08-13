# PaddleOCR FastAPI OCR Service


基于 PaddleOCR 的 OCR 文字识别服务。

提供图片上传接口，实现图片文字检测与识别，并通过 FastAPI 提供 HTTP API 服务。


## 功能特点

- 支持中文图片文字识别
- 基于 PaddleOCR
- FastAPI 接口服务
- 返回识别文本
- 返回文字置信度


## 技术栈

- Python
- FastAPI
- PaddleOCR
- OpenCV
- Uvicorn


## 项目结构


```text
ocr
│
├── main.py              # FastAPI服务入口
├── requirements.txt     # Python依赖
├── README.md            # 项目说明
├── .gitignore           # Git忽略文件
│
└── test.jpg             # 测试图片(不上传)
环境要求

Python >= 3.10

推荐：

Linux
NVIDIA GPU
CUDA
安装依赖
pip install -r requirements.txt
启动服务
python main.py

启动成功：

Uvicorn running on http://0.0.0.0:8000
API接口
OCR文字识别

请求方式：

POST /ocr

请求参数：

参数	类型	说明
file	File	上传图片

示例：

curl -X POST \
-F "file=@test.jpg" \
http://127.0.0.1:8000/ocr

返回：

{
    "success": true,
    "text": [
        "中华人民共和国"
    ],
    "score": [
        0.99
    ]
}
部署说明
Linux启动
python main.py
后台运行
nohup python main.py > ocr.log 2>&1 &
