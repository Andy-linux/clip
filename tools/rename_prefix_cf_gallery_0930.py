#!/usr/bin/env python3
"""批量为子目录内未带前缀的图片文件加上 post_id_ 前缀。
用法:
  python tools/rename_prefix_cf_gallery_0930.py --root "D:\\workspace\\clip\\output\\cf_gallery_0930" --exts .webp,.jpg --dry-run
"""

from pathlib import Path
import csv
import sys
import argparse

DEFAULT_ROOT = Path(r"D:\\workspace\\clip\\output\\cf_gallery_0930")
DEFAULT_EXTS = {'.webp', '.jpg', '.jpeg', '.png', '.bmp'}

parser = argparse.ArgumentParser(description='为 post 子文件夹内的图像文件加上 post_id_ 前缀')
parser.add_argument('--root', type=str, default=str(DEFAULT_ROOT), help='目标根路径')
parser.add_argument('--exts', type=str, default=','.join(sorted(DEFAULT_EXTS)), help='允许的扩展名，逗号分隔，带点或不带点')
parser.add_argument('--log', type=str, default='batch_rename_cf_gallery_0930.csv', help='CSV 日志文件')
parser.add_argument('--dry-run', action='store_true', help='仅预览不实际重命名')
parser.add_argument('--yes', action='store_true', help='跳过确认直接执行（在非 dry-run 模式下慎用）')
args = parser.parse_args()

root = Path(args.root)
exts = set('.' + e.strip('.') for e in args.exts.split(','))
log_file = Path(args.log)

summary = {
    'total_posts': 0,
    'total_files_seen': 0,
    'will_rename': 0,
    'renamed': 0,
    'skipped_already_prefixed': 0,
    'skipped_target_exists': 0,
    'errors': 0,
}

if not root.exists() or not root.is_dir():
    print(f"错误：路径不存在或不是目录: {root}")
    sys.exit(1)

# 首先做一次遍历统计并记录计划操作
planned = []
for post_dir in sorted(root.iterdir()):
    if not post_dir.is_dir():
        continue
    post_id = post_dir.name
    summary['total_posts'] += 1
    for p in post_dir.iterdir():
        if not p.is_file():
            continue
        if p.suffix.lower() not in exts:
            continue
        summary['total_files_seen'] += 1
        if p.name.startswith(f"{post_id}_"):
            summary['skipped_already_prefixed'] += 1
            continue
        new_name = f"{post_id}_{p.name}"
        new_path = p.parent / new_name
        if new_path.exists():
            summary['skipped_target_exists'] += 1
            continue
        planned.append((post_id, p, new_path))

summary['will_rename'] = len(planned)

# 输出预览
print("根路径:", root)
print(f"扫描帖子数: {summary['total_posts']}, 总图片文件: {summary['total_files_seen']}")
print(f"已带前缀跳过: {summary['skipped_already_prefixed']}, 目标已存在跳过: {summary['skipped_target_exists']}")
print(f"计划重命名数量: {summary['will_rename']}")

if args.dry_run:
    print('\nDry-run 模式，未做实际重命名。输出前三个计划示例：')
    for i, (post_id, src, dst) in enumerate(planned[:10]):
        print(f"{i+1}. {src} -> {dst}")
    print('\n若确认无误，请在命令中去掉 --dry-run 并加上 --yes 执行实际重命名')
    sys.exit(0 if planned else 0)

# 非 dry-run：确认
if not args.yes:
    ans = input(f"将要重命名 {len(planned)} 个文件，确认执行？(y/n) ")
    if ans.lower() not in ('y', 'yes'):
        print('已取消')
        sys.exit(0)

# 执行并记录日志
with log_file.open('w', encoding='utf-8', newline='') as csvf:
    writer = csv.writer(csvf)
    writer.writerow(['post_id','original_path','new_path','status','error'])

    for post_id, src, dst in planned:
        try:
            src.rename(dst)
            writer.writerow([post_id, str(src), str(dst), 'renamed', ''])
            summary['renamed'] += 1
        except Exception as e:
            writer.writerow([post_id, str(src), str(dst), 'error', str(e)])
            summary['errors'] += 1

# 最后打印总结
print('\n操作完成')
print(f"日志文件: {log_file.resolve()}")
print(f"计划重命名: {summary['will_rename']}, 成功: {summary['renamed']}, 错误: {summary['errors']}")
