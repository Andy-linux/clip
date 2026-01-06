"""
Step4 图像结构统计脚本
从 Step3 (STEP3_OUTPUT_ROOT) 或指定路径读取图像，生成JSONL格式的结构统计文件
"""

import os
import json
import sys
import re
from pathlib import Path
from tqdm import tqdm
import argparse

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))
import config

def get_trailing_number(filename):
    """
    从文件名提取尾部数字用于排序
    例：3562307_123.webp → 123
    例：3562307_0.webp → 0
    """
    match = re.search(r'_(\d+)\.\w+$', filename)
    if match:
        return int(match.group(1))
    return float('inf')  # 无法匹配的文件放到最后

def create_file_structure_jsonl(root_path, output_file, allowed_extensions):
    """
    遍历指定路径，仅统计指定后缀的图像文件结构，并以JSONL格式流式写入。

    :param root_path: 要扫描的目标根路径 (Path对象或字符串).
    :param output_file: 输出的JSONL文件路径 (Path对象或字符串).
    :param allowed_extensions: 一个包含允许的文件后缀名（小写，以'.'开头）的元组或列表.
    """
    root_path = Path(root_path)
    output_file = Path(output_file)
    
    # 检查根路径是否存在
    if not root_path.is_dir():
        print(f"错误：提供的路径 '{root_path}' 不是一个有效的目录。")
        return False

    # 获取所有直接子目录（即post_id文件夹）
    try:
        post_folders = [d.name for d in root_path.iterdir() if d.is_dir()]
        post_folders.sort()  # 排序便于一致性
    except OSError as e:
        print(f"错误：无法访问路径 '{root_path}'。请检查权限。错误信息: {e}")
        return False
        
    if not post_folders:
        print(f"警告：在 '{root_path}' 下没有找到任何文件夹。")
        return False

    # 创建输出目录
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    # 使用tqdm创建进度条
    progress_bar = tqdm(total=len(post_folders), desc="处理文件夹中", unit="folder")
    
    # 统计信息
    stats = {
        'total_folders': len(post_folders),
        'processed_folders': 0,
        'total_files': 0,
    }
    
    # 开始写入JSONL文件（每行一个JSON对象）
    try:
        with open(output_file, 'w', encoding='utf-8') as f:

            for folder_name in post_folders:
                post_id = folder_name
                folder_path = root_path / folder_name
                image_list = []
                
                try:
                    # 遍历文件夹内部的文件
                    for filename in folder_path.iterdir():
                        # 检查是否是文件，并且文件后缀是否在允许的列表中
                        if filename.is_file():
                            # 获取文件后缀并转为小写，用于不区分大小写的比较
                            file_ext = filename.suffix.lower()
                            if file_ext in allowed_extensions:
                                image_list.append(filename.name)
                    
                    # 只有当image_list不为空时才写入记录，避免空的条目
                    if image_list:
                        image_list.sort(key=get_trailing_number)  # 按文件名尾部数字排序
                        data_entry = {
                            "post_id": post_id,
                            "image_count": len(image_list),
                            "image_list": image_list
                        }
                        
                        json_string = json.dumps(data_entry, ensure_ascii=False)
                        f.write(f'{json_string}\n')  # 每行一个JSON对象
                        stats['total_files'] += len(image_list)
                        
                except OSError as e:
                    print(f"\n警告：无法处理文件夹 '{folder_path}'。已跳过。错误信息: {e}")
                
                stats['processed_folders'] += 1
                # 更新进度条
                progress_bar.update(1)

    except IOError as e:
        print(f"\n错误：无法写入到输出文件 '{output_file}'。请检查磁盘空间和权限。错误信息: {e}")
        progress_bar.close()
        return False
    finally:
        progress_bar.close()  # 确保进度条在结束或出错时关闭
    
    # 输出统计信息
    print(f"\n" + "=" * 70)
    print(f"📊 处理统计")
    print(f"=" * 70)
    print(f"扫描路径:      {root_path}")
    print(f"输出文件:      {output_file}")
    print(f"处理文件夹:    {stats['processed_folders']}/{stats['total_folders']}")
    print(f"统计文件总数:  {stats['total_files']}")
    print(f"=" * 70)
    print(f"✅ 处理完成！数据已保存到 '{output_file}'（JSONL格式）。")
    
    return True


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Step4: 图像结构统计（JSONL格式）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python -m src.step4_image_structure                                    # 使用默认配置（Step3输出）
  python -m src.step4_image_structure --input /path/to/input             # 指定输入路径
  python -m src.step4_image_structure --input /path/to/input --output /path/to/output.jsonl  # 指定输入和输出
        """
    )
    parser.add_argument(
        '--input',
        type=str,
        default=None,
        help=f'输入路径（默认: {config.STEP4_INPUT_ROOT}）'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help=f'输出JSONL文件路径（默认: {config.STEP4_OUTPUT_FILE}）'
    )
    parser.add_argument(
        '--extensions',
        type=str,
        default=None,
        help=f'图像文件扩展名（逗号分隔，小写带点，默认: {",".join(config.STEP4_IMAGE_EXTENSIONS)}）'
    )
    
    args = parser.parse_args()
    
    # 确定输入路径
    input_path = Path(args.input) if args.input else config.STEP4_INPUT_ROOT
    
    # 确定输出文件
    output_file = Path(args.output) if args.output else config.STEP4_OUTPUT_FILE
    
    # 确定文件扩展名
    if args.extensions:
        extensions = tuple(f'.{ext.strip(".")}' for ext in args.extensions.split(','))
    else:
        extensions = config.STEP4_IMAGE_EXTENSIONS
    
    # 打印配置信息
    print("=" * 70)
    print("🎨 Step4 图像结构统计")
    print("=" * 70)
    print(f"输入路径:     {input_path}")
    print(f"输出文件:     {output_file}")
    print(f"扩展名:       {extensions}")
    print("-" * 70)
    
    # 执行统计
    success = create_file_structure_jsonl(input_path, output_file, extensions)
    
    if not success:
        sys.exit(1)
