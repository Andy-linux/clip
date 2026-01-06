import os
import sys
import time
import threading
import logging
import fnmatch
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import boto3
from botocore.client import Config
from botocore.exceptions import ClientError, NoCredentialsError
from tqdm import tqdm

# 脚本概述
#
# 使用: python download_files_from_r2.py <输出目录> --bucket <存储桶名称> [--file-list <文件清单路径> | --prefix <R2对象前缀>] --threads [线程数]
#
# 功能:
#   - 从指定的 Cloudflare R2 存储桶下载文件。
#   - 支持两种模式来指定要下载的文件:
#     1. --file-list: 提供一个文本文件，每行包含一个要下载的 R2 对象键。
#     2. --prefix: 提供一个 R2 对象键的前缀（支持通配符 *），下载所有匹配该前缀的文件。
#   - 使用多线程并行下载文件以提高效率。
#   - 将下载的文件保存到指定的本地输出目录，并保持其在 R2 中的目录结构。
#   - 提供详细的日志记录、下载进度条和最终的统计信息。
#   - 记录下载失败的文件，并提供重试功能。
#
# 依赖:
#   - boto3: AWS SDK for Python，用于与 R2 的 S3 兼容 API 进行交互。
#   - tqdm: 用于显示美观的进度条。
#
# 配置:
#   - 脚本通过环境变量获取 R2 的凭证和配置信息，请确保在运行前设置以下变量:
#     - R2_ACCOUNT_ID: Cloudflare 账户 ID。
#     - R2_ACCESS_KEY_ID: R2 API 令牌的访问密钥 ID。
#     - R2_SECRET_ACCESS_KEY: R2 API 令牌的秘密访问密钥。

class R2Downloader:
    """
    用于从 Cloudflare R2 批量下载文件的工具类
    """

    def __init__(self, bucket_name):
        self.client = None
        self.bucket = bucket_name
        self.lock = threading.Lock()
        self.max_workers = 10  # 默认连接池大小
        self.download_stats = {
            'total': 0,
            'success': 0,
            'failed': 0,
            'skipped': 0
        }
        self.failed_files = []
        self.setup_logging()

    def setup_logging(self):
        """
        设置日志系统
        """
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = log_dir / f"download_{timestamp}.log"
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file, encoding='utf-8'),
                logging.StreamHandler(sys.stdout)
            ]
        )
        self.logger = logging.getLogger(__name__)
        self.logger.info(f"日志系统初始化完成，日志文件: {log_file}")
        self.log_file = log_file

    def get_client(self):
        """
        获取或创建 S3 客户端
        """
        if self.client is None:
            with self.lock:
                if self.client is None:
                    try:
                        account_id = os.environ["R2_ACCOUNT_ID"]
                        access_key = os.environ["R2_ACCESS_KEY_ID"]
                        secret_key = os.environ["R2_SECRET_ACCESS_KEY"]
                        endpoint = os.environ.get("R2_ENDPOINT", f"https://{account_id}.r2.cloudflarestorage.com")

                        self.logger.info("正在建立 R2 连接...")
                        start_time = time.time()
                        
                        self.client = boto3.client(
                            "s3",
                            endpoint_url=endpoint,
                            aws_access_key_id=access_key,
                            aws_secret_access_key=secret_key,
                            region_name="auto",
                            config=Config(
                                s3={"addressing_style": "virtual"},
                                signature_version="s3v4",
                                retries={'max_attempts': 3},
                                max_pool_connections=self.max_workers
                            ),
                        )
                        
                        self.client.head_bucket(Bucket=self.bucket)
                        end_time = time.time()
                        self.logger.info(f"R2 连接建立成功，用时: {end_time - start_time:.2f} 秒")
                        
                    except NoCredentialsError:
                        self.logger.error("未找到 R2 凭证。请设置环境变量：R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY")
                        sys.exit(1)
                    except Exception as e:
                        self.logger.error(f"连接 R2 失败: {e}")
                        sys.exit(1)
        return self.client

    def get_files_from_prefix(self, prefix):
        """
        根据前缀和通配符从 R2 获取文件列表
        """
        self.logger.info(f"正在从 R2 存储桶 '{self.bucket}' 中获取匹配 '{prefix}' 的文件列表...")
        files_to_download = []
        try:
            client = self.get_client()
            paginator = client.get_paginator('list_objects_v2')
            
            # 优化：只获取通配符前的部分作为前缀，减少API返回的数据量
            wildcard_chars = ['*', '?', '[']
            wildcard_positions = [prefix.find(char) for char in wildcard_chars if prefix.find(char) != -1]
            
            if wildcard_positions:
                first_wildcard_pos = min(wildcard_positions)
                search_prefix = prefix[:first_wildcard_pos]
            else:
                search_prefix = prefix

            self.logger.info(f"使用API前缀 '{search_prefix}' 进行搜索...")

            for page in paginator.paginate(Bucket=self.bucket, Prefix=search_prefix):
                if 'Contents' in page:
                    for obj in page['Contents']:
                        key = obj['Key']
                        if fnmatch.fnmatch(key, prefix):
                            files_to_download.append(key)
            
            self.logger.info(f"找到 {len(files_to_download)} 个匹配的文件")
            return files_to_download
        except Exception as e:
            self.logger.error(f"从 R2 获取文件列表失败: {e}")
            return []

    def get_files_from_list_file(self, file_path):
        """
        从文件清单中读取要下载的文件列表
        """
        self.logger.info(f"正在从文件 '{file_path}' 中读取下载列表...")
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                files = [line.strip() for line in f if line.strip()]
            self.logger.info(f"从文件清单中加载了 {len(files)} 个文件")
            return files
        except FileNotFoundError:
            self.logger.error(f"文件清单 '{file_path}' 未找到")
            return []
        except Exception as e:
            self.logger.error(f"读取文件清单失败: {e}")
            return []

    def download_single_file(self, r2_key, output_dir):
        """
        从 R2 下载单个文件
        """
        local_path = Path(output_dir) / r2_key
        try:
            # 确保本地目录存在
            local_path.parent.mkdir(parents=True, exist_ok=True)

            # 检查文件是否已存在且大小相同
            if local_path.exists():
                try:
                    head = self.get_client().head_object(Bucket=self.bucket, Key=r2_key)
                    r2_size = head['ContentLength']
                    local_size = local_path.stat().st_size
                    if r2_size == local_size:
                        self.download_stats['skipped'] += 1
                        return True
                except Exception:
                    # 如果检查失败，则继续下载
                    pass

            start_time = time.time()
            self.get_client().download_file(self.bucket, r2_key, str(local_path))
            end_time = time.time()
            
            file_size = local_path.stat().st_size
            download_time = end_time - start_time
            speed = file_size / 1024 / download_time if download_time > 0 else 0
            
            if self.download_stats['success'] % 100 == 0:
                self.logger.info(f"下载成功: {r2_key} -> {local_path} ({file_size/1024:.1f} KB, {download_time:.2f}s, {speed:.1f} KB/s)")
            
            self.download_stats['success'] += 1
            return True
            
        except Exception as e:
            self.logger.error(f"下载失败: {r2_key}, 错误: {e}")
            self.failed_files.append({'r2_key': r2_key, 'error': str(e)})
            self.download_stats['failed'] += 1
            # 清理不完整的文件
            if local_path.exists():
                local_path.unlink()
            return False

    def download_files_parallel(self, file_list, output_dir, max_workers=5):
        """
        并行下载文件列表
        """
        self.max_workers = max_workers
        self.download_stats['total'] = len(file_list)
        
        if not file_list:
            self.logger.warning("没有找到需要下载的文件")
            return
            
        self.logger.info(f"开始并行下载 {len(file_list)} 个文件，使用 {max_workers} 个线程")
        start_time = time.time()
        
        with tqdm(total=len(file_list), desc="下载进度", unit="file", ncols=100) as pbar:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_key = {
                    executor.submit(self.download_single_file, r2_key, output_dir): r2_key
                    for r2_key in file_list
                }
                
                for future in as_completed(future_to_key):
                    pbar.update(1)
                    pbar.set_postfix({
                        '成功': self.download_stats['success'],
                        '失败': self.download_stats['failed'],
                        '跳过': self.download_stats['skipped']
                    })

        end_time = time.time()
        total_time = end_time - start_time
        self.logger.info(f"下载完成！总用时: {total_time:.2f} 秒")
        self.print_stats()

    def print_stats(self):
        """
        打印下载统计信息
        """
        self.logger.info("=== 下载统计 ===")
        self.logger.info(f"总文件数: {self.download_stats['total']}")
        self.logger.info(f"成功下载: {self.download_stats['success']}")
        self.logger.info(f"跳过文件: {self.download_stats['skipped']}")
        self.logger.info(f"失败文件: {self.download_stats['failed']}")
        
        if self.failed_files:
            self.logger.warning("失败文件列表:")
            for item in self.failed_files[:10]:
                self.logger.warning(f"  {item['r2_key']}: {item['error']}")
            if len(self.failed_files) > 10:
                self.logger.warning(f"  ... 还有 {len(self.failed_files) - 10} 个失败文件")

    def save_failed_files_log(self, log_file="failed_downloads.txt"):
        """
        保存失败文件列表到日志文件
        """
        if self.failed_files:
            with open(log_file, 'w', encoding='utf-8') as f:
                for item in self.failed_files:
                    f.write(f"{item['r2_key']}\n")
            self.logger.info(f"失败文件列表已保存到: {log_file}，可用于 --file-list 参数进行重试。")

def main():
    """
    主函数
    """
    import argparse
    parser = argparse.ArgumentParser(description="从 Cloudflare R2 下载文件。")
    parser.add_argument("output_dir", help="保存下载文件的本地目录。")
    parser.add_argument("--bucket", required=True, help="要下载的 R2 存储桶名称。")
    
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--file-list", help="包含要下载的 R2 对象键的文件清单（每行一个）。")
    group.add_argument("--prefix", help="要下载的 R2 对象键的前缀（支持通配符 '*'）。")
    
    parser.add_argument("--threads", type=int, default=5, help="并行下载的线程数（默认为 5）。")

    args = parser.parse_args()

    output_dir = args.output_dir
    bucket_name = args.bucket
    max_workers = args.threads

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"创建目录: {output_dir}")

    downloader = R2Downloader(bucket_name=bucket_name)
    
    downloader.logger.info("开始下载任务")
    downloader.logger.info(f"存储桶: {bucket_name}")
    downloader.logger.info(f"输出目录: {output_dir}")
    downloader.logger.info(f"线程数: {max_workers}")
    downloader.logger.info("-" * 50)

    try:
        file_list = []
        if args.file_list:
            downloader.logger.info(f"模式: 文件清单 ({args.file_list})")
            file_list = downloader.get_files_from_list_file(args.file_list)
        elif args.prefix:
            downloader.logger.info(f"模式: 前缀/通配符 ({args.prefix})")
            file_list = downloader.get_files_from_prefix(args.prefix)

        if not file_list:
            downloader.logger.warning("没有找到要下载的文件。")
            return

        downloader.download_files_parallel(file_list, output_dir, max_workers)
        
        downloader.save_failed_files_log()
        
        if downloader.failed_files:
            retry = input("\n检测到下载失败的文件。是否立即使用文件清单模式重试? (y/n): ").lower().strip()
            if retry in ['y', 'yes']:
                failed_log_path = "failed_downloads.txt"
                downloader.logger.info(f"开始重试，使用清单文件: {failed_log_path}")
                retry_list = downloader.get_files_from_list_file(failed_log_path)
                downloader.failed_files.clear()
                downloader.download_stats['failed'] = 0
                downloader.download_files_parallel(retry_list, output_dir, max_workers)
                downloader.save_failed_files_log("retry_failed_downloads.txt")

    except KeyboardInterrupt:
        downloader.logger.warning("用户中断下载")
        downloader.print_stats()
        downloader.save_failed_files_log("interrupted_downloads.txt")
    except Exception as e:
        downloader.logger.error(f"程序执行出错: {e}", exc_info=True)
        downloader.print_stats()
        downloader.save_failed_files_log("error_downloads.txt")

if __name__ == "__main__":
    main()