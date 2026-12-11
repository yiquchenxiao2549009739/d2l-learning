"""9.4–9.8 演示的统一运行和记录入口。"""
import argparse
import json

import torch

from lessons.ch09.recurrent_lab import REPORT, scratch


def run(section, experiment, summary, *, uses_corpus=False, report_dir=REPORT,
        download_help='下载并校验教材英法数据'):
    parser = argparse.ArgumentParser(description=summary)
    parser.add_argument('--guided', action='store_true', help='显示中文标题和主要结果')
    parser.add_argument('--record', action='store_true', help='保存正式实验 JSON')
    parser.add_argument('--quick', action='store_true', help='仅检查流程')
    if uses_corpus:
        parser.add_argument('--download', action='store_true', help=download_help)
    args = parser.parse_args()
    if args.quick and args.record:
        parser.error('--quick 和 --record 请分开使用')
    torch.set_num_threads(1)
    result = experiment(args)
    body = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.record:
        report_dir.mkdir(parents=True, exist_ok=True)
        scratch.save(report_dir / f'{section.replace(".", "_")}_metrics.json', body)
    if args.guided:
        print(f'{section} {summary}')
        print(json.dumps(result.pop('summary'), ensure_ascii=False, indent=2))
    else:
        print(body)
