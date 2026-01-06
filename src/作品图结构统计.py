import os
import json
import sys
from tqdm import tqdm

def create_file_structure_json(root_path, output_file, allowed_extensions):
    """
    遍历指定路径，仅统计指定后缀的图像文件结构，并以流式写入的方式生成JSON文件。

    :param root_path: 要扫描的目标根路径.
    :param output_file: 输出的JSON文件名.
    :param allowed_extensions: 一个包含允许的文件后缀名（小写，以'.'开头）的元组或列表.
    """
    # 检查根路径是否存在
    if not os.path.isdir(root_path):
        print(f"错误：提供的路径 '{root_path}' 不是一个有效的目录。")
        return

    # 获取所有直接子目录（即post_id文件夹）
    try:
        post_folders = [d for d in os.listdir(root_path) if os.path.isdir(os.path.join(root_path, d))]
    except OSError as e:
        print(f"错误：无法访问路径 '{root_path}'。请检查权限。错误信息: {e}")
        return
        
    if not post_folders:
        print(f"警告：在 '{root_path}' 下没有找到任何文件夹。")
        return

    # 使用tqdm创建进度条
    progress_bar = tqdm(total=len(post_folders), desc="处理文件夹中", unit="folder")
    
    # 开始写入JSONL文件（每行一个JSON对象）
    try:
        with open(output_file, 'w', encoding='utf-8') as f:

            for i, folder_name in enumerate(post_folders):
                post_id = folder_name
                folder_path = os.path.join(root_path, folder_name)
                image_list = []
                
                try:
                    # 遍历文件夹内部的文件
                    for filename in os.listdir(folder_path):
                        # 组合完整文件路径
                        full_file_path = os.path.join(folder_path, filename)
                        
                        # 检查是否是文件，并且文件后缀是否在允许的列表中
                        if os.path.isfile(full_file_path):
                            # 获取文件后缀并转为小写，用于不区分大小写的比较
                            file_ext = os.path.splitext(filename)[1].lower()
                            if file_ext in allowed_extensions:
                                image_list.append(filename)
                    
                    # 只有当image_list不为空时才写入记录，避免空的条目
                    if image_list:
                        data_entry = {
                            "post_id": post_id,
                            "image_list": image_list
                        }
                        
                        json_string = json.dumps(data_entry, ensure_ascii=False)
                        f.write(f'{json_string}\n')  # 每行一个JSON对象
                        
                except OSError as e:
                    print(f"\n警告：无法处理文件夹 '{folder_path}'。已跳过。错误信息: {e}")
                
                # 更新进度条
                progress_bar.update(1)

            pass  # JSONL格式无需结尾标记

    except IOError as e:
        print(f"\n错误：无法写入到输出文件 '{output_file}'。请检查磁盘空间和权限。错误信息: {e}")
    finally:
        progress_bar.close() # 确保进度条在结束或出错时关闭
        print(f"\n处理完成！数据已保存到 '{output_file}'（JSONL格式）。")

if __name__ == '__main__':
    # --- 配置区域 ---
    # 1. 请将此路径修改为您要扫描的实际路径
    target_path = r"D:\workspace\eh\data\gallery_20250831"
    
    # 2. 输出的JSON文件名
    output_json_file = r"D:\workspace\eh\check\gallery_20250831_image_structure.json"
    
    # 3. 【新增】定义要统计的图片文件后缀名（请确保都是小写，并以'.'开头）
    # 您可以根据需要自行添加或删除，例如添加 '.tiff', '.svg' 等
    IMAGE_EXTENSIONS = ('.gif', '.webp')

    # --- 执行脚本 ---
    print(f"开始扫描路径: {target_path}")
    print(f"仅统计以下类型的文件: {', '.join(IMAGE_EXTENSIONS)}")
    print(f"结果将保存到: {output_json_file}")
    
    # 检查路径是否包含反斜杠，并提示用户
    if '\\' in target_path:
        print("提示：路径中包含反斜杠'\\', 在某些环境下可能需要转义或使用原始字符串(r'')。")

    create_file_structure_json(target_path, output_json_file, IMAGE_EXTENSIONS)