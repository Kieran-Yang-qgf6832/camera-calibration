"""命令行标定入口；标定流程统一委托给 src/pipeline.py。"""
import argparse
import os
import sys
from datetime import datetime

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT_DIR, 'src'))

from pipeline import CalibrationConfig, run


def parse_arguments():
    parser = argparse.ArgumentParser(description='棋盘格相机标定')
    parser.add_argument('--model', choices=('pinhole', 'fisheye'), default='pinhole')
    parser.add_argument('--stereo', action='store_true', help='双目标定，输入目录需包含 left/ 和 right/')
    parser.add_argument('--input', default=None, help='标定图片目录；默认 data/')
    parser.add_argument('--output', default=None, help='结果目录；默认 output/<时间戳>/')
    parser.add_argument('--pattern', nargs=2, type=int, default=(11, 8), metavar=('W', 'H'))
    parser.add_argument('--square-size', type=float, default=4.0)
    return parser.parse_args()


def main():
    args = parse_arguments()
    input_dir = os.path.abspath(args.input or os.path.join(ROOT_DIR, 'data'))
    output_dir = os.path.abspath(args.output or os.path.join(
        ROOT_DIR, 'output', datetime.now().strftime('%Y%m%d_%H%M%S')
    ))
    config = CalibrationConfig(
        model=args.model,
        stereo=args.stereo,
        input_dir=input_dir,
        output_dir=output_dir,
        pattern_size=tuple(args.pattern),
        square_size=args.square_size,
    )
    outcome = run(config)
    if not outcome.success:
        return 1
    if not outcome.acceptance_passed:
        print('⚠️ 标定已计算并保存，但未达到验收标准。')
        return 2
    print(f'✅ {config.label}标定完成: {output_dir}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
