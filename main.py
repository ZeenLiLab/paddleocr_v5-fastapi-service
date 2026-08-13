# -*- coding: utf-8 -*-

import asyncio
import json
import logging
import os
import time
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import uvicorn

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from paddleocr import PaddleOCR
from starlette.concurrency import run_in_threadpool


# ==================== 基础配置 ====================

SERVICE_NAME = "PaddleOCR Service"
SERVICE_VERSION = "1.1.0"

OCR_DEVICE = os.getenv("OCR_DEVICE", "gpu:0")

# 图片边缘留白，防止靠近边缘的文字漏检
PAD_SIZE = 64

# 小图片最大放大倍数
MIN_LONG_SIDE = 960
MAX_UPSCALE_RATIO = 2.0

# 上传和图片尺寸限制
MAX_FILE_SIZE = 20 * 1024 * 1024
MAX_IMAGE_PIXELS = 30_000_000
MAX_IMAGE_SIDE = 10_000
READ_CHUNK_SIZE = 1024 * 1024

# 过滤低置信度乱码，可根据实际情况在 0.2～0.5 之间调整
MIN_RECOGNITION_SCORE = 0.35


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger("paddleocr_service")

# 避免 OpenCV 创建过多 CPU 线程
cv2.setNumThreads(1)


app = FastAPI(
    title=SERVICE_NAME,
    version=SERVICE_VERSION,
    description="基于 PaddleOCR 的中文图片文字识别服务",
)


# ==================== OCR 模型 ====================

logger.info("正在初始化 PaddleOCR，设备：%s", OCR_DEVICE)

ocr = PaddleOCR(
    lang="ch",
    device=OCR_DEVICE,

    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=True,

    text_det_limit_side_len=1280,
    text_det_limit_type="max",
    text_det_box_thresh=0.3,
    text_det_unclip_ratio=2.0,

    text_rec_score_thresh=MIN_RECOGNITION_SCORE,
)

logger.info("PaddleOCR 初始化完成")

# 同一个 GPU OCR 实例通常不适合并发调用。
# 使用锁避免并发请求导致显存上涨、结果错乱或推理异常。
ocr_lock = asyncio.Lock()


# ==================== 自定义异常 ====================

class UploadTooLargeError(Exception):
    pass


class InvalidImageError(Exception):
    pass


class ImageTooLargeError(Exception):
    pass


# ==================== 工具函数 ====================

def error_response(message: str, status_code: int) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "success": False,
            "message": message,
        },
    )


async def read_upload_content(file: UploadFile) -> bytearray:
    """
    分块读取上传文件，防止一次读取超大文件耗尽内存。
    """
    content = bytearray()

    while True:
        chunk = await file.read(READ_CHUNK_SIZE)

        if not chunk:
            break

        if len(content) + len(chunk) > MAX_FILE_SIZE:
            raise UploadTooLargeError(
                "image file is too large, maximum size is 20 MB"
            )

        content.extend(chunk)

    if not content:
        raise InvalidImageError("empty image file")

    return content


def improve_low_contrast_image(img: np.ndarray) -> np.ndarray:
    """
    对低对比度图片做温和增强。
    只有在图片对比度明显不足时才处理，避免破坏正常图片。
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    low_value, high_value = np.percentile(gray, [5, 95])
    contrast_range = float(high_value - low_value)

    if contrast_range >= 80:
        return img

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lightness, channel_a, channel_b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=1.6,
        tileGridSize=(8, 8),
    )

    enhanced_lightness = clahe.apply(lightness)

    enhanced_lab = cv2.merge(
        (
            enhanced_lightness,
            channel_a,
            channel_b,
        )
    )

    return cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2BGR,
    )


def preprocess_image(img: np.ndarray) -> np.ndarray:
    """
    图片预处理：

    1. 对尺寸较小的图片适度放大；
    2. 对低对比度图片进行增强；
    3. 添加白色边缘，减少边缘文字漏检。
    """
    height, width = img.shape[:2]
    long_side = max(height, width)

    if long_side < MIN_LONG_SIDE:
        scale_ratio = min(
            MIN_LONG_SIDE / float(long_side),
            MAX_UPSCALE_RATIO,
        )

        new_width = max(1, int(round(width * scale_ratio)))
        new_height = max(1, int(round(height * scale_ratio)))

        img = cv2.resize(
            img,
            (new_width, new_height),
            interpolation=cv2.INTER_CUBIC,
        )

    img = improve_low_contrast_image(img)

    img = cv2.copyMakeBorder(
        img,
        PAD_SIZE,
        PAD_SIZE,
        PAD_SIZE,
        PAD_SIZE,
        cv2.BORDER_CONSTANT,
        value=(255, 255, 255),
    )

    return np.ascontiguousarray(img)


def decode_and_preprocess(content: bytearray) -> np.ndarray:
    """
    解码并预处理上传图片。
    """
    image_array = np.frombuffer(
        content,
        dtype=np.uint8,
    )

    img = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR,
    )

    if img is None or img.size == 0:
        raise InvalidImageError(
            "invalid or unsupported image"
        )

    height, width = img.shape[:2]

    if (
        height > MAX_IMAGE_SIDE
        or width > MAX_IMAGE_SIDE
        or height * width > MAX_IMAGE_PIXELS
    ):
        raise ImageTooLargeError(
            "image resolution is too large"
        )

    return preprocess_image(img)


def normalize_result_data(result: Any) -> Dict[str, Any]:
    """
    兼容 PaddleOCR 不同版本的结果格式：

    - result.json 是字典；
    - result.json 是 JSON 字符串；
    - result.json 是方法；
    - 结果包含多层 res 字段。
    """
    if isinstance(result, dict):
        data = result
    else:
        data = getattr(result, "json", None)

        if callable(data):
            data = data()

    if isinstance(data, str):
        data = json.loads(data)

    if not isinstance(data, dict):
        return {}

    # PaddleOCR 的结果有时会被包装在多层 res 中
    for _ in range(8):
        nested_data = data.get("res")

        if nested_data is None:
            break

        if isinstance(nested_data, str):
            nested_data = json.loads(nested_data)

        if not isinstance(nested_data, dict):
            break

        data = nested_data

    return data


def parse_ocr_result(
    results: Any,
) -> Tuple[List[str], List[float]]:
    """
    提取识别文字和置信度，并过滤空文字、无效分数及低置信度结果。
    """
    texts = []
    scores = []

    if results is None:
        return texts, scores

    for result in results:
        try:
            data = normalize_result_data(result)

            rec_texts = data.get("rec_texts")
            rec_scores = data.get("rec_scores")

            if rec_texts is None:
                rec_texts = []

            if rec_scores is None:
                rec_scores = []

            rec_texts = list(rec_texts)
            rec_scores = list(rec_scores)

            for index, raw_text in enumerate(rec_texts):
                text = str(raw_text).strip()

                if not text:
                    continue

                if index < len(rec_scores):
                    try:
                        score = float(rec_scores[index])
                    except (TypeError, ValueError):
                        score = 0.0
                else:
                    score = 0.0

                if not np.isfinite(score):
                    continue

                if score < MIN_RECOGNITION_SCORE:
                    continue

                texts.append(text)
                scores.append(round(score, 4))

        except Exception:
            logger.exception("解析单条 PaddleOCR 结果失败")

    return texts, scores


def run_ocr(img: np.ndarray) -> Tuple[List[str], List[float]]:
    """
    执行 OCR 推理。
    """
    results = ocr.predict(img)

    return parse_ocr_result(results)


# ==================== API ====================

@app.get("/")
def health_check():
    return {
        "service": "ocr",
        "status": "running",
        "version": SERVICE_VERSION,
        "device": OCR_DEVICE,
    }


@app.get("/health")
def health():
    return {
        "success": True,
        "status": "healthy",
    }


@app.post("/ocr")
async def ocr_api(
    file: UploadFile = File(...),
):
    request_start_time = time.perf_counter()

    try:
        content = await read_upload_content(file)

        # 串行执行图片解码和 OCR，避免大量请求同时占用内存和 GPU 显存
        async with ocr_lock:
            img = await run_in_threadpool(
                decode_and_preprocess,
                content,
            )

            height, width = img.shape[:2]

            texts, scores = await run_in_threadpool(
                run_ocr,
                img,
            )

        elapsed_time = time.perf_counter() - request_start_time

        logger.info(
            "OCR 完成：filename=%s, bytes=%d, image=%dx%d, "
            "count=%d, elapsed=%.3fs",
            file.filename,
            len(content),
            width,
            height,
            len(texts),
            elapsed_time,
        )

        data = [
            {
                "text": text,
                "score": score,
            }
            for text, score in zip(texts, scores)
        ]

        return {
            "success": True,
            "count": len(data),
            "text": "\n".join(texts),
            "data": data,
            "elapsed_time": round(elapsed_time, 3),
        }

    except UploadTooLargeError as exc:
        logger.warning(
            "上传文件过大：filename=%s",
            file.filename,
        )
        return error_response(
            str(exc),
            status_code=413,
        )

    except ImageTooLargeError as exc:
        logger.warning(
            "图片分辨率过大：filename=%s",
            file.filename,
        )
        return error_response(
            str(exc),
            status_code=413,
        )

    except InvalidImageError as exc:
        logger.warning(
            "无效图片：filename=%s, error=%s",
            file.filename,
            exc,
        )
        return error_response(
            str(exc),
            status_code=400,
        )

    except cv2.error:
        logger.exception(
            "OpenCV 图片处理失败：filename=%s",
            file.filename,
        )
        return error_response(
            "image decoding or processing failed",
            status_code=400,
        )

    except Exception:
        logger.exception(
            "OCR 处理失败：filename=%s",
            file.filename,
        )
        return error_response(
            "OCR processing failed",
            status_code=500,
        )

    finally:
        try:
            await file.close()
        except Exception:
            logger.warning(
                "关闭上传文件失败：filename=%s",
                file.filename,
            )


if __name__ == "__main__":
    # GPU 模型建议只启动一个 worker，否则每个 worker 都会加载一份模型并占用显存
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8001,
        workers=1,
        access_log=True,
    )
