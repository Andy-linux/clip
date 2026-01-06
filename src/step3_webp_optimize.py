"""
Step3 后处理脚本：WebP格式优化
从 Step2 (SELECTED_OUTPUT_ROOT) 读取图像，优化后输出到 STEP3_OUTPUT_ROOT

特性：
- ✅ 幂等性：跳过已存在且有效的文件
- ✅ 并行处理：多进程加速
- ✅ 预加载机制：减缓IO压力
- ✅ 日志记录：统一到logs文件夹
- ✅ 输出验证：确保文件有效性
"""

import sys
from pathlib import Path
from typing import Tuple, Dict, Optional
from PIL import Image
from tqdm import tqdm
import argparse
import logging
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
from queue import Queue
from threading import Thread
import shutil

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))
import config


import config


def setup_logger(log_dir: Path, verbose: bool = True) -> logging.Logger:
    """设置日志系统"""
    log_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"step3_webp_{timestamp}.log"
    error_log = log_dir / f"step3_errors_{timestamp}.log"
    
    # 主日志
    logger = logging.getLogger('WebPOptimizer')
    logger.setLevel(logging.DEBUG)
    
    # 文件处理器（详细日志）
    fh = logging.FileHandler(log_file, encoding='utf-8')
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(
        '%(asctime)s [%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    ))
    
    # 错误文件处理器
    eh = logging.FileHandler(error_log, encoding='utf-8')
    eh.setLevel(logging.ERROR)
    eh.setFormatter(logging.Formatter(
        '%(asctime)s [%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    ))
    
    logger.addHandler(fh)
    logger.addHandler(eh)
    
    # 控制台处理器（可选）
    if verbose:
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        ch.setFormatter(logging.Formatter('%(message)s'))
        logger.addHandler(ch)
    
    logger.info(f"日志文件: {log_file}")
    logger.info(f"错误日志: {error_log}")
    
    return logger


def validate_webp(file_path: Path) -> bool:
    """验证WebP文件是否有效"""
    try:
        with Image.open(file_path) as img:
            img.verify()
        # 再次打开检查实际内容
        with Image.open(file_path) as img:
            img.load()
        return True
    except Exception:
        return False


def check_needs_processing(img_path: Path, dst_path: Path, max_size: int, logger: logging.Logger, skip_small_webp: bool) -> Tuple[bool, str]:
    """
    检查图像是否需要处理

    Returns:
        (needs_processing, reason)
        needs_processing: True=需要处理, False=不需要处理
        reason: 处理原因 ("目标已存在且有效", "需要复制", "需要转换", "检查失败"等)
    """
    # 检查目标文件是否已存在且有效（幂等性）
    if dst_path.exists():
        if validate_webp(dst_path):
            # 检查尺寸是否符合要求
            try:
                with Image.open(dst_path) as img:
                    max_dim = max(img.size)
                    if max_dim <= max_size:
                        return False, "目标已存在且有效"
            except Exception as e:
                logger.warning(f"检查目标文件失败 {dst_path.name}: {e}")
        else:
            logger.warning(f"目标文件损坏，需重新生成: {dst_path.name}")
            dst_path.unlink()  # 删除损坏的文件

    # 检查源文件
    if img_path.suffix.lower() != '.webp':
        return True, "需要转换"  # 非WebP格式需要转换

    try:
        with Image.open(img_path) as img:
            width, height = img.size
            max_dim = max(width, height)

            if max_dim > max_size:
                return True, "需要转换"  # 尺寸超标需要转换

            # 检查图像模式
            if img.mode != 'RGB':
                return True, "需要转换"  # 非RGB模式需要转换

            # 如果开启跳过功能且符合条件
            if skip_small_webp:
                return True, "需要复制"  # 符合条件，只需复制

            # 未开启跳过功能，即使符合条件也需要转换
            return True, "需要转换"
    except Exception as e:
        return True, f"检查失败: {e}"


def process_single_image(args: Tuple[Path, Path, int, int, int, bool, bool]) -> Dict:
    """
    处理单张图像（在子进程中执行）

    Args:
        args: (src_path, dst_path, max_size, quality, method, skip_small_webp, force)

    Returns:
        处理结果字典
    """
    src_path, dst_path, max_size, quality, method, skip_small_webp, force = args
    
    result = {
        'src': str(src_path),
        'dst': str(dst_path),
        'success': False,
        'action': '',  # 'converted', 'copied', 'skipped', 'failed'
        'original_size': 0,
        'output_size': 0,
        'error': None,
    }
    
    try:
        # 检查源文件大小
        result['original_size'] = src_path.stat().st_size
        
        # 创建输出目录
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        
        # 检查目标文件是否已存在且有效（幂等性）
        # 如果 force=True，则跳过幂等性检查，强制重新处理
        if not force and dst_path.exists() and validate_webp(dst_path):
            with Image.open(dst_path) as img:
                max_dim = max(img.size)
                if max_dim <= max_size:
                    result['action'] = 'skipped'
                    result['output_size'] = dst_path.stat().st_size
                    result['success'] = True
                    return result
        
        # 检查是否可以直接复制
        if skip_small_webp and src_path.suffix.lower() == '.webp':
            with Image.open(src_path) as img:
                max_dim = max(img.size)
                if max_dim <= max_size and img.mode == 'RGB':
                    # 直接复制
                    shutil.copy2(src_path, dst_path)
                    result['action'] = 'copied'
                    result['output_size'] = dst_path.stat().st_size
                    result['success'] = True
                    return result
        
        # 需要转换
        with Image.open(src_path) as img:
            # 1. 缩放
            width, height = img.size
            max_dim = max(width, height)
            
            if max_dim > max_size:
                scale = max_size / max_dim
                new_width = int(width * scale)
                new_height = int(height * scale)
                img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
            
            # 2. 移除透明通道
            if img.mode in ('RGBA', 'LA', 'P'):
                background = Image.new('RGB', img.size, (255, 255, 255))
                if img.mode == 'P':
                    img = img.convert('RGBA')
                if img.mode in ('RGBA', 'LA'):
                    background.paste(img, mask=img.split()[-1])
                else:
                    background.paste(img)
                img = background
            elif img.mode != 'RGB':
                img = img.convert('RGB')
            
            # 3. 保存为WebP
            img.save(dst_path, 'WEBP', quality=quality, method=method)
        
        # 验证输出
        if not validate_webp(dst_path):
            raise ValueError("生成的WebP文件验证失败")
        
        result['action'] = 'converted'
        result['output_size'] = dst_path.stat().st_size
        result['success'] = True
        
    except Exception as e:
        result['error'] = str(e)
        result['action'] = 'failed'
    
    return result


class WebPOptimizer:
    """WebP 格式优化器"""
    
    def __init__(self, verbose: bool = True):
        self.input_root = config.SELECTED_OUTPUT_ROOT
        self.output_root = config.STEP3_OUTPUT_ROOT
        self.max_size = config.STEP3_MAX_SIZE
        self.webp_quality = config.STEP3_WEBP_QUALITY
        self.webp_method = config.STEP3_WEBP_METHOD
        self.workers = config.STEP3_WORKERS
        self.skip_small_webp = config.STEP3_SKIP_SMALL_WEBP
        
        # 设置日志
        self.logger = setup_logger(config.STEP3_LOG_DIR, verbose)
        
        # 统计信息
        self.stats = {
            'total': 0,
            'skipped': 0,       # 已存在有效文件
            'converted': 0,     # 转换处理
            'copied': 0,        # 直接复制
            'failed': 0,
            'original_size': 0,
            'optimized_size': 0,
        }
    
    def collect_image_files(self) -> Dict[Path, Path]:
        """
        收集所有需要处理的图像文件
        
        Returns:
            {src_path: dst_path} 映射字典
        """
        file_mapping = {}
        
        if not self.input_root.exists():
            self.logger.error(f"输入路径不存在: {self.input_root}")
            return file_mapping
        
        self.logger.info("扫描文件...")
        
        # 遍历所有图像文件
        for src_file in self.input_root.rglob('*'):
            if not src_file.is_file():
                continue
            
            # 只处理图像文件
            if src_file.suffix.lower() not in config.IMAGE_EXTENSIONS:
                continue
            
            # 计算相对路径
            rel_path = src_file.relative_to(self.input_root)
            
            # 输出路径（确保扩展名为.webp）
            dst_file = self.output_root / rel_path.parent / (rel_path.stem + '.webp')
            
            file_mapping[src_file] = dst_file
        
        self.logger.info(f"找到 {len(file_mapping)} 个文件")
        return file_mapping
    
    def run(self, force: bool = False):
        """执行优化处理"""
        print("=" * 70)
        print("🎨 Step3 WebP 优化处理")
        print("=" * 70)
        print(f"输入路径: {self.input_root}")
        print(f"输出路径: {self.output_root}")
        print(f"日志目录: {config.STEP3_LOG_DIR}")
        print(f"最大尺寸: {self.max_size}px")
        print(f"WebP质量: {self.webp_quality}")
        print(f"压缩方法: {self.webp_method}")
        print(f"并行进程: {self.workers}")
        print(f"跳过小 WebP: {'是' if self.skip_small_webp else '否'}")
        print("-" * 70)
        
        self.logger.info("=" * 70)
        self.logger.info("开始 Step3 WebP 优化处理")
        self.logger.info(f"输入: {self.input_root}")
        self.logger.info(f"输出: {self.output_root}")
        
        # 收集文件
        file_mapping = self.collect_image_files()
        self.stats['total'] = len(file_mapping)
        
        if self.stats['total'] == 0:
            print("⚠️  未找到任何图像文件")
            self.logger.warning("未找到任何图像文件")
            return
        
        print(f"\n找到 {self.stats['total']} 个文件")
        
        # 准备任务列表
        tasks = [
            (src, dst, self.max_size, self.webp_quality, self.webp_method, self.skip_small_webp, force)
            for src, dst in file_mapping.items()
        ]
        
        # 并行处理
        print("\n🔄 开始处理...")
        self.logger.info(f"使用 {self.workers} 个进程并行处理")
        
        with ProcessPoolExecutor(max_workers=self.workers) as executor:
            # 提交所有任务
            futures = {executor.submit(process_single_image, task): task for task in tasks}
            
            # 使用tqdm显示进度
            with tqdm(total=len(tasks), desc="处理进度", unit="张") as pbar:
                for future in as_completed(futures):
                    result = future.result()
                    
                    # 更新统计
                    if result['success']:
                        self.stats['original_size'] += result['original_size']
                        self.stats['optimized_size'] += result['output_size']
                        
                        if result['action'] == 'skipped':
                            self.stats['skipped'] += 1
                        elif result['action'] == 'copied':
                            self.stats['copied'] += 1
                        elif result['action'] == 'converted':
                            self.stats['converted'] += 1
                    else:
                        self.stats['failed'] += 1
                        self.logger.error(f"处理失败 {Path(result['src']).name}: {result['error']}")
                    
                    pbar.update(1)
        
        # 输出统计
        self._print_statistics()
        self.logger.info("处理完成")
        self.logger.info("=" * 70)
    
    def _print_statistics(self):
        """输出统计信息"""
        print("\n" + "=" * 70)
        print("📊 处理统计")
        print("=" * 70)
        print(f"总文件数:   {self.stats['total']:>8}")
        print(f"已跳过:     {self.stats['skipped']:>8}  (已存在且有效)")
        print(f"已转换:     {self.stats['converted']:>8}  (格式转换/缩放)")
        print(f"已复制:     {self.stats['copied']:>8}  (直接复制)")
        print(f"失败:       {self.stats['failed']:>8}")
        print("-" * 70)
        
        # 大小统计
        original_mb = self.stats['original_size'] / (1024 * 1024)
        optimized_mb = self.stats['optimized_size'] / (1024 * 1024)
        
        print(f"原始大小:   {original_mb:>8.2f} MB")
        print(f"优化后:     {optimized_mb:>8.2f} MB")
        
        if self.stats['original_size'] > 0:
            ratio = (1 - optimized_mb / original_mb) * 100
            print(f"压缩率:     {ratio:>8.2f}%")
        
        print("=" * 70)
        
        # 日志记录
        self.logger.info(f"总文件: {self.stats['total']}, "
                        f"跳过: {self.stats['skipped']}, "
                        f"转换: {self.stats['converted']}, "
                        f"复制: {self.stats['copied']}, "
                        f"失败: {self.stats['failed']}")
        self.logger.info(f"原始大小: {original_mb:.2f}MB, "
                        f"优化后: {optimized_mb:.2f}MB")
        
        if self.stats['failed'] > 0:
            print(f"⚠️  有 {self.stats['failed']} 个文件处理失败，详见错误日志")
            self.logger.warning(f"有 {self.stats['failed']} 个文件处理失败")
        else:
            print("✅ 所有文件处理完成")
            self.logger.info("所有文件处理成功")


def main():
    parser = argparse.ArgumentParser(
        description="Step3: WebP 格式优化处理",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python -m src.step3_webp_optimize              # 正常运行（自动跳过已存在文件）
  python -m src.step3_webp_optimize --dry-run    # 预览模式
  python -m src.step3_webp_optimize --force      # 强制重新处理所有文件
        """
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='仅统计，不实际处理'
    )
    parser.add_argument(
        '--force',
        action='store_true',
        help='强制重新处理所有文件（忽略已存在的文件）'
    )
    parser.add_argument(
        '--quiet',
        action='store_true',
        help='安静模式（仅输出到日志文件）'
    )
    
    args = parser.parse_args()
    
    if args.dry_run:
        print("⚠️  Dry-run 模式（仅统计）")
        optimizer = WebPOptimizer(verbose=not args.quiet)
        file_mapping = optimizer.collect_image_files()
        print(f"将处理 {len(file_mapping)} 个文件")
        
        # 统计需要处理的文件
        need_convert = 0
        can_skip = 0
        can_copy = 0
        
        for src_file, dst_file in file_mapping.items():
            needs_processing, reason = check_needs_processing(
                src_file,
                dst_file,
                config.STEP3_MAX_SIZE,
                optimizer.logger,
                optimizer.skip_small_webp,
            )
            if not needs_processing:
                can_skip += 1
            elif reason == "需要复制":
                can_copy += 1
            elif reason == "需要转换":
                need_convert += 1
            else:
                # 其他原因（如检查失败）也计入需要转换
                need_convert += 1
        
        print(f"可跳过:   {can_skip} (已存在且有效)")
        print(f"需转换:   {need_convert}")
        print(f"需复制:   {can_copy}")
    else:
        optimizer = WebPOptimizer(verbose=not args.quiet)
        optimizer.run(force=args.force)


if __name__ == "__main__":
    main()
