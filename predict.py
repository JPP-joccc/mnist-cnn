"""单张图片推理：输出数字与置信度"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from data import get_inference_transform
from model import DigitCNN


def prepare_mnist_image(image: Image.Image) -> Image.Image:
    """
    将任意输入转为 MNIST 风格：白字黑底、居中、28×28。
    适用于上传图、摄像头截图、画板手写等来源。
    """
    gray = np.array(image.convert("L"), dtype=np.float32)
    h, w = gray.shape

    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    if border.mean() > gray.mean():
        gray = 255.0 - gray

    threshold = max(float(gray.max()) * 0.15, 10.0)
    ys, xs = np.where(gray > threshold)
    if len(xs) == 0:
        return Image.fromarray(gray.astype(np.uint8)).resize((28, 28), Image.Resampling.LANCZOS)

    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    pad = max(x1 - x0, y1 - y0) * 0.2
    x0 = max(0, int(x0 - pad))
    y0 = max(0, int(y0 - pad))
    x1 = min(w - 1, int(x1 + pad))
    y1 = min(h - 1, int(y1 + pad))

    cropped = gray[y0 : y1 + 1, x0 : x1 + 1]
    pil_crop = Image.fromarray(cropped.astype(np.uint8))
    pil_crop = pil_crop.resize((20, 20), Image.Resampling.LANCZOS)
    crop_arr = np.array(pil_crop, dtype=np.float32)

    canvas = np.zeros((28, 28), dtype=np.float32)
    oy, ox = (28 - 20) // 2, (28 - 20) // 2
    canvas[oy : oy + 20, ox : ox + 20] = crop_arr

    return Image.fromarray(canvas.astype(np.uint8), mode="L")


def load_model(checkpoint_path: Union[str, Path], device: torch.device) -> DigitCNN:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = DigitCNN()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def predict_pil_image(
    model: DigitCNN,
    image: Image.Image,
    device: torch.device,
) -> Tuple[int, float, Dict[int, float]]:
    """对 PIL 图片推理，返回 (预测数字, 置信度, 各类别概率)。"""
    transform = get_inference_transform()
    prepared = prepare_mnist_image(image)
    tensor = transform(prepared).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).squeeze(0)

    digit = int(probs.argmax().item())
    confidence = float(probs[digit].item())
    all_probs = {i: float(probs[i].item()) for i in range(10)}

    return digit, confidence, all_probs


def predict_image(
    model: DigitCNN,
    image_path: Union[str, Path],
    device: torch.device,
) -> Tuple[int, float, Dict[int, float]]:
    """
    对单张图片进行推理。

    返回: (预测数字, 置信度, 各类别概率)
    """
    image = Image.open(image_path)
    return predict_pil_image(model, image, device)


def main():
    parser = argparse.ArgumentParser(description="MNIST 单张图片推理")
    parser.add_argument("image", type=str, help="图片路径 (png/jpg 等)")
    parser.add_argument(
        "--model",
        type=str,
        default="./checkpoints/mnist_cnn.pth",
        help="模型 checkpoint 路径",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="显示概率最高的前 k 个类别",
    )
    args = parser.parse_args()

    image_path = Path(args.image)
    model_path = Path(args.model)

    if not image_path.exists():
        raise FileNotFoundError(f"图片不存在: {image_path}")
    if not model_path.exists():
        raise FileNotFoundError(
            f"模型不存在: {model_path}\n请先运行: python train.py"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(model_path, device)

    digit, confidence, all_probs = predict_image(model, image_path, device)

    print(f"图片: {image_path}")
    print(f"识别结果: {digit}")
    print(f"置信度: {confidence:.2%}")

    ranked = sorted(all_probs.items(), key=lambda x: x[1], reverse=True)
    print(f"\nTop-{args.top_k} 概率:")
    for cls, prob in ranked[: args.top_k]:
        bar = "█" * int(prob * 30)
        print(f"  {cls}: {prob:.2%} {bar}")


if __name__ == "__main__":
    main()
