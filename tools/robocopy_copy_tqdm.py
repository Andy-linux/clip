import subprocess
import os
import logging
import time
from datetime import datetime
from tqdm import tqdm

# #################################################################################################
# 脚本功能:
#   - 本脚本是 Windows Robocopy 命令的一个 Python 封装，旨在提供一个可视化的进度条。
#   - 它利用 Robocopy 的高效和多线程能力来复制大量文件，同时使用 `tqdm` 库来显示实时进度。
#
# 实现原理:
#   1. 预先扫描源文件夹，统计需要复制的文件总数，作为进度条的最大值。
#   2. 记录目标文件夹在复制开始前的初始文件数。
#   3. 在后台通过 `subprocess` 启动 Robocopy 进程。
#   4. 主程序循环监控目标文件夹的当前文件数，通过 `(当前数 - 初始数)` 来计算已复制的文件量，并更新进度条。
#   5. 复制结束后，检查 Robocopy 的返回码以确认任务是否成功。
#
# Robocopy 复制/覆盖逻辑:
#   - 文件比较基于【完整文件名】，包含扩展名 (例如 `file.txt` 和 `file.log` 是两个不同的文件)。
#   - 默认行为是智能同步，不是强制覆盖。
#   - 只有当找到同名文件，且源文件比目标文件【更新】(修改时间更晚)或【大小不同】时，才会执行覆盖。
#   - 如果目标位置不存在同名文件，则视为新文件直接复制。
#   - 脚本使用的参数会确保复制文件的内容、属性和时间戳。
#
# 注意事项:
#   - 本脚本仅适用于 Windows 系统，因为它依赖于 `robocopy.exe`。
#   - 进度条基于【文件数量】，而非【文件大小】。复制单个大文件时，进度条会长时间不动。
#   - 监控进度会周期性地扫描目标磁盘，可能会产生一定的 I/O 开销。
# #################################################################################################

# --- 配置区域 ---
# 源路径
SOURCE_DIR = r"D:\workspace\eh\data"
# 目标路径
DEST_DIR = r"D:\workspace\vlm\restricted-interleave\gallery\data"
# Robocopy的多线程数量 (建议值为8到16，可根据CPU核心数调整)
THREAD_COUNT = 16
# 日志文件路径
LOG_FILE = f"robocopy_log_{datetime.now():%Y%m%d_%H%M%S}.txt"
# 进度条更新频率（秒）
PROGRESS_UPDATE_INTERVAL = 2

# 设置日志记录
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    handlers=[logging.FileHandler(LOG_FILE),
                              logging.StreamHandler()])

def count_files_in_dir(path):
    """
    计算一个路径下的文件总数。如果路径不存在，返回0。
    """
    if not os.path.isdir(path):
        return 0
    
    count = 0
    try:
        # 使用 os.scandir 性能通常比 os.walk 略好，因为它不递归进入所有子目录的细节
        for entry in os.scandir(path):
            if entry.is_dir():
                count += count_files_in_dir(entry.path)
            else:
                count += 1
    except OSError as e:
        logging.warning(f"扫描路径时出错: {path}, 错误: {e}")
    return count

def run_robocopy_with_progress():
    """
    通过监控目标文件夹来显示robocopy的执行进度。
    已修复处理目标文件夹预存文件的bug。
    """
    # 1.A: 扫描源文件夹，获取需要复制的总文件数
    logging.info("开始预扫描源文件夹以计算文件总数...")
    total_files_to_copy = count_files_in_dir(SOURCE_DIR)
    if total_files_to_copy == 0:
        logging.info("源文件夹为空或不存在，无需复制。")
        return
    logging.info(f"预扫描完成，源文件夹共计 {total_files_to_copy} 个文件。")

    # 1.B: 扫描目标文件夹，获取初始文件基线
    os.makedirs(DEST_DIR, exist_ok=True)
    logging.info("正在扫描目标文件夹以获取初始文件数...")
    initial_dest_files = count_files_in_dir(DEST_DIR)
    logging.info(f"目标文件夹初始文件数为: {initial_dest_files}")

    # 2. 构建Robocopy命令
    robocopy_command = [
        "robocopy", SOURCE_DIR, DEST_DIR,
        "/E", "/COPY:DAT", f"/MT:{THREAD_COUNT}",
        "/R:2", "/W:5", "/NP", "/NJH", "/NJS",
        f"/LOG:{LOG_FILE}" # Robocopy日志依然生成，用于详细排错
    ]
    
    logging.info(f"将执行Robocopy命令: {' '.join(robocopy_command)}")
    logging.info(f"详细日志将被记录在: {LOG_FILE}")
    
    # 3. 在后台启动 Robocopy 进程
    process = subprocess.Popen(robocopy_command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding='utf-8', errors='ignore')

    # 4. 在主线程中创建并更新进度条
    with tqdm(total=total_files_to_copy, desc="文件复制进度", unit="个") as pbar:
        while process.poll() is None:  # 当进程还在运行时
            current_total_dest_files = count_files_in_dir(DEST_DIR)
            
            # 核心修正：进度是当前文件数减去初始文件数
            newly_copied_count = current_total_dest_files - initial_dest_files
            newly_copied_count = max(0, newly_copied_count) # 确保进度不为负

            # 更新进度条到当前已复制的数量
            # pbar.n 是进度条的当前值，我们直接更新它
            update_amount = newly_copied_count - pbar.n
            if update_amount > 0:
                pbar.update(update_amount)
            
            time.sleep(PROGRESS_UPDATE_INTERVAL)

    # 5. 进程结束后，做最后一次检查和更新，确保进度条达到100%
    final_total_dest_files = count_files_in_dir(DEST_DIR)
    final_newly_copied = max(0, final_total_dest_files - initial_dest_files)
    
    update_amount = final_newly_copied - pbar.n
    if update_amount > 0:
        pbar.update(update_amount)
    
    # 6. 检查Robocopy的最终结果
    stdout, stderr = process.communicate() # 获取最终输出
    if process.returncode >= 8:
        logging.error(f"Robocopy 执行出现严重错误，返回码: {process.returncode}。")
        if stderr:
             logging.error(f"错误详情: {stderr}")
    else:
        # 如果robocopy报告成功，但进度条没满，可能是因为覆盖的文件没有增加总数
        # 此时，我们相信robocopy的结果，直接将进度条补满
        if pbar.n < total_files_to_copy:
            pbar.update(total_files_to_copy - pbar.n)
        logging.info(f"Robocopy 执行成功，返回码: {process.returncode} (小于8表示成功)。")

    logging.info(f"所有操作已完成。请检查目标文件夹和日志文件 '{LOG_FILE}'。")

if __name__ == "__main__":
    run_robocopy_with_progress()