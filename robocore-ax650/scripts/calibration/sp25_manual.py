#!/usr/bin/env python3
"""Press Enter from SSH to save stationary SP25 image/quaternion pairs."""
import argparse
import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def request(path, method='GET'):
    data = b'{}' if method == 'POST' else None
    req = Request('http://127.0.0.1:8765' + path, data=data, method=method)
    try:
        with urlopen(req, timeout=15) as response:
            return json.load(response)
    except HTTPError as error:
        raise RuntimeError(json.load(error).get('error', str(error))) from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--total', type=int, default=20)
    args = parser.parse_args()
    print(f'SP25 手眼采集，共 {args.total} 个姿态。每次停稳后回车拍摄，q 退出。')
    while True:
        status = request('/status')
        count = status['captures']
        if count >= args.total:
            print(f'已保存 {count} 组。请回复“完成”，随后计算外参。')
            return
        answer = input(f'已保存 {count}/{args.total}，移动云台并停稳约 1 秒后回车：')
        if answer.strip().lower() == 'q':
            return
        if answer.strip():
            print('回车拍摄，q 退出。')
            continue
        try:
            result = request('/capture', 'POST')
            print(f"保存成功 {result['count']}/{args.total}，RMS {result['reprojection_rms_px']:.3f} px")
        except RuntimeError as error:
            print(f'未保存：{error}')


if __name__ == '__main__':
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print('\n已保存的数据保留。')
