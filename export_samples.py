"""从测试集导出若干样本图片，便于推理测试"""

import argparse
from pathlib import Path

from torchvision import datasets


def main():
    parser = argparse.ArgumentParser(description="导出 MNIST 测试样本")
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--output-dir", type=str, default="./samples")
    parser.add_argument("--count", type=int, default=10)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    test_set = datasets.MNIST(
        root=args.data_dir, train=False, download=True
    )

    for i in range(min(args.count, len(test_set))):
        image, label = test_set[i]
        path = output_dir / f"digit_{label}_{i:04d}.png"
        image.save(path)
        print(f"保存: {path}")

    print(f"\n共导出 {min(args.count, len(test_set))} 张至 {output_dir.resolve()}")


if __name__ == "__main__":
    main()
