import os
import sys
import time
import threading
import logging
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import boto3
from botocore.client import Config
from botocore.exceptions import ClientError, NoCredentialsError
from tqdm import tqdm
from dotenv import load_dotenv

# 加载 .env 文件中的环境变量
load_dotenv()

# 脚本概述
#
# 使用:python upload_images_to_r2_v2.3.py <图片目录路径> [线程数] [是否检查已存在]
#
# 功能:
#   - 递归扫描指定目录（及其所有子目录）中的图片文件（.webp, .gif）。
#   - 将文件名中的所有下划线 `_` 替换为斜杠 `/`，以创建 R2 对象键。例如 `123_45_6.webp` -> `123/45/6.webp`。
#   - 使用多线程并行上传文件到 Cloudflare R2 存储桶。
#   - 支持缓存 R2 上已存在的文件列表，以避免重复上传并提高效率。
#   - 提供详细的日志记录、上传进度条和最终的统计信息。
#   - 记录上传失败的文件，并提供交互式重试功能。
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
#     - R2_BUCKET: 要上传到的 R2 存储桶名称。

class R2ImageUploader:
    """
    用于批量上传图片到 Cloudflare R2 的工具类
    复用连接，提高上传效率
    """
    
    def __init__(self):
        self.client = None
        self.bucket = None
        self.lock = threading.Lock()
        self.max_workers = 10  # 默认连接池大小
        self.upload_stats = {
            'total': 0,
            'success': 0,
            'failed': 0,
            'skipped': 0
        }
        self.failed_files = []
        self.existing_files_cache = set()  # 缓存已存在的文件
        self.cache_loaded = False
        self.setup_logging()
        
    def setup_logging(self):
        """
        设置日志系统
        """
        # 创建日志目录
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        
        # 生成带时间戳的日志文件名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = log_dir / f"upload_{timestamp}.log"
        
        # 配置日志格式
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
        
        # 保存日志文件路径供后续使用
        self.log_file = log_file
        
    def get_client(self):
        """
        获取或创建 S3 客户端（单例模式）
        """
        if self.client is None:
            with self.lock:
                if self.client is None:  # 双重检查
                    try:
                        account_id = os.environ["R2_ACCOUNT_ID"]
                        access_key = os.environ["R2_ACCESS_KEY_ID"]
                        secret_key = os.environ["R2_SECRET_ACCESS_KEY"]
                        endpoint = os.environ.get("R2_ENDPOINT", f"https://{account_id}.r2.cloudflarestorage.com")
                        self.bucket = os.environ["R2_BUCKET"]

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
                        
                        # 测试连接
                        self.client.head_bucket(Bucket=self.bucket)
                        
                        end_time = time.time()
                        self.logger.info(f"R2 连接建立成功，用时: {end_time - start_time:.2f} 秒")
                        
                    except NoCredentialsError:
                        self.logger.error("未找到 R2 凭证。请设置环境变量：R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_BUCKET")
                        sys.exit(1)
                    except Exception as e:
                        self.logger.error(f"连接 R2 失败: {e}")
                        sys.exit(1)
                        
        return self.client
    
    def load_existing_files_cache(self, prefix=""):
        """
        一次性加载所有已存在的文件到缓存中
        这可以大幅提高检查速度，避免每个文件都进行一次API调用
        """
        if self.cache_loaded:
            return
            
        self.logger.info("正在加载已存在文件列表到缓存...")
        start_time = time.time()
        
        try:
            client = self.get_client()
            paginator = client.get_paginator('list_objects_v2')
            
            # 使用分页器获取所有对象
            page_count = 0
            for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
                page_count += 1
                if 'Contents' in page:
                    for obj in page['Contents']:
                        self.existing_files_cache.add(obj['Key'])
                
                # 每处理10页显示一次进度
                if page_count % 10 == 0:
                    self.logger.info(f"已处理 {page_count} 页，缓存文件数: {len(self.existing_files_cache)}")
            
            end_time = time.time()
            self.cache_loaded = True
            
            self.logger.info(f"缓存加载完成！共 {len(self.existing_files_cache)} 个已存在文件，用时: {end_time - start_time:.2f} 秒")
            
        except Exception as e:
            self.logger.error(f"加载缓存失败: {e}")
            # 如果加载缓存失败，不影响后续上传，只是会逐个检查
            self.cache_loaded = False
    
    def check_file_exists(self, key):
        """
        检查文件在 R2 中是否已存在
        优先使用缓存，如果缓存未加载则进行API调用
        """
        if self.cache_loaded:
            return key in self.existing_files_cache
        
        # 缓存未加载时的原有逻辑
        try:
            self.get_client().head_object(Bucket=self.bucket, Key=key)
            return True
        except ClientError as e:
            error_code = e.response['Error']['Code']
            if error_code == '404':
                return False
            else:
                # 其他错误，假设文件不存在
                return False
    
    def convert_filename(self, local_path):
        """
        转换文件名：将所有下划线替换为斜杠
        例如：
        3048939_0.webp -> 3048939/0.webp
        12345_p0_cover.webp -> 12345/p0/cover.webp
        """
        path_obj = Path(local_path)
        filename = path_obj.name
        
        # 检查是否是图片文件
        if not filename.lower().endswith(('.webp', '.gif')):
            return None
            
        # 移除文件扩展名
        stem = path_obj.stem
        extension = path_obj.suffix
        
        # 将所有下划线替换为斜杠
        key_path = stem.replace('_', '/')
        
        # 重新组合成 R2 key
        r2_key = f"{key_path}{extension}"
        
        return r2_key
    
    def upload_single_file(self, local_path, r2_key, check_exists=True):
        """
        上传单个文件到 R2
        """
        try:
            # 检查文件是否已存在
            if check_exists and self.check_file_exists(r2_key):
                self.upload_stats['skipped'] += 1
                return True
                
            # 上传文件
            start_time = time.time()
            
            self.get_client().upload_file(local_path, self.bucket, r2_key)
            end_time = time.time()
            
            file_size = os.path.getsize(local_path)
            upload_time = end_time - start_time
            speed = file_size / 1024 / upload_time if upload_time > 0 else 0
            
            # 更新缓存
            if self.cache_loaded:
                self.existing_files_cache.add(r2_key)
            
            # 只在每100个文件时记录详细日志，减少IO
            if self.upload_stats['success'] % 100 == 0:
                self.logger.info(f"上传成功: {local_path} -> {r2_key} ({file_size/1024:.1f} KB, {upload_time:.2f}s, {speed:.1f} KB/s)")
            
            self.upload_stats['success'] += 1
            return True
            
        except Exception as e:
            self.logger.error(f"上传失败: {local_path} -> {r2_key}, 错误: {e}")
            self.failed_files.append({'local_path': local_path, 'r2_key': r2_key, 'error': str(e)})
            self.upload_stats['failed'] += 1
            return False
    
    def scan_image_files(self, base_dir):
        """
        递归扫描指定目录下的所有图片文件
        返回 (local_path, r2_key) 元组列表
        """
        image_files = []
        base_path = Path(base_dir)
        self.logger.info(f"正在递归扫描目录: {base_dir}")

        # 支持的图片格式
        image_extensions = {'.webp', '.gif'}

        for root, _, files in os.walk(base_dir):
            for filename in files:
                if Path(filename).suffix.lower() in image_extensions:
                    local_path = os.path.join(root, filename)
                    r2_key = self.convert_filename(local_path)
                    if r2_key:
                        image_files.append((local_path, r2_key))

        self.logger.info(f"找到 {len(image_files)} 个图片文件")
        return image_files
    
    def upload_files_parallel(self, file_list, max_workers=5, check_exists=True):
        """
        并行上传文件列表
        """
        self.max_workers = max_workers  # 更新连接池大小以匹配线程数
        self.upload_stats['total'] = len(file_list)
        
        if not file_list:
            self.logger.warning("没有找到需要上传的文件")
            return
        
        # 如果需要检查已存在文件，先加载缓存
        if check_exists:
            self.load_existing_files_cache()
            
        self.logger.info(f"开始并行上传 {len(file_list)} 个文件，使用 {max_workers} 个线程")
        start_time = time.time()
        
        # 创建tqdm进度条，每100个更新一次以减少IO
        with tqdm(
            total=len(file_list),
            desc="上传进度",
            unit="file",
            ncols=100,
            bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]',
            mininterval=1.0  # 最少1秒更新一次
        ) as pbar:
            
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                # 提交所有上传任务
                future_to_file = {
                    executor.submit(self.upload_single_file, local_path, r2_key, check_exists): (local_path, r2_key)
                    for local_path, r2_key in file_list
                }
                
                # 处理完成的任务
                completed_count = 0
                for future in as_completed(future_to_file):
                    local_path, r2_key = future_to_file[future]
                    completed_count += 1
                    
                    try:
                        result = future.result()
                        
                        # 每100个文件或最后更新一次进度条信息
                        if completed_count % 100 == 0 or completed_count == len(file_list):
                            success_rate = (self.upload_stats['success'] / (self.upload_stats['success'] + self.upload_stats['failed'] + 1)) * 100 if (self.upload_stats['success'] + self.upload_stats['failed']) > 0 else 100
                            pbar.set_postfix({
                                '成功': self.upload_stats['success'],
                                '失败': self.upload_stats['failed'],
                                '跳过': self.upload_stats['skipped'],
                                '成功率': f'{success_rate:.1f}%'
                            })
                        
                        pbar.update(1)
                        
                    except Exception as e:
                        self.logger.error(f"任务执行异常: {local_path} -> {r2_key}, 错误: {e}")
                        self.upload_stats['failed'] += 1
                        pbar.update(1)
        
        end_time = time.time()
        total_time = end_time - start_time
        
        self.logger.info(f"上传完成！总用时: {total_time:.2f} 秒")
        self.print_stats()
    
    def print_stats(self):
        """
        打印上传统计信息
        """
        self.logger.info("=== 上传统计 ===")
        self.logger.info(f"总文件数: {self.upload_stats['total']}")
        self.logger.info(f"成功上传: {self.upload_stats['success']}")
        self.logger.info(f"跳过文件: {self.upload_stats['skipped']}")
        self.logger.info(f"失败文件: {self.upload_stats['failed']}")
        
        if self.failed_files:
            self.logger.warning(f"失败文件列表:")
            for item in self.failed_files[:10]:  # 只显示前10个失败的文件
                self.logger.warning(f"  {item['local_path']} -> {item['r2_key']}: {item['error']}")
            if len(self.failed_files) > 10:
                self.logger.warning(f"  ... 还有 {len(self.failed_files) - 10} 个失败文件")
    
    def save_failed_files_log(self, log_file="failed_uploads.txt"):
        """
        保存失败文件列表到日志文件
        """
        if self.failed_files:
            with open(log_file, 'w', encoding='utf-8') as f:
                f.write("# 上传失败的文件列表\n")
                f.write("# 格式: 本地路径 -> R2键名: 错误信息\n\n")
                for item in self.failed_files:
                    f.write(f"{item['local_path']} -> {item['r2_key']}: {item['error']}\n")
            self.logger.info(f"失败文件列表已保存到: {log_file}")
    
    def retry_failed_uploads(self, max_workers=3):
        """
        重试失败的上传
        """
        if not self.failed_files:
            self.logger.info("没有失败的文件需要重试")
            return
            
        self.logger.info(f"开始重试 {len(self.failed_files)} 个失败的文件")
        
        retry_list = [(item['local_path'], item['r2_key']) for item in self.failed_files]
        self.failed_files.clear()  # 清空失败列表
        
        # 重置部分统计
        self.upload_stats['failed'] = 0
        
        self.upload_files_parallel(retry_list, max_workers, check_exists=False)

def main():
    """
    主函数
    """
    if len(sys.argv) < 2:
        print("用法:")
        print("  python upload_images_to_r2_v2.py <图片目录路径> [线程数] [是否检查已存在]")
        print("  例如: python upload_images_to_r2_v2.py . 5 true")
        print("  例如: python upload_images_to_r2_v2.py f:/hf_example_data 8 false")
        print("  例如: python upload_images_to_r2_v2.py f:/hf_example_data/3048023 5 true  # 上传单个目录")
        sys.exit(1)
    
    # 解析参数
    base_dir = sys.argv[1]
    max_workers = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    check_exists = sys.argv[3].lower() != 'false' if len(sys.argv) > 3 else True
    
    if not os.path.exists(base_dir):
        print(f"错误: 目录不存在: {base_dir}")
        sys.exit(1)
    
    # 创建上传器
    uploader = R2ImageUploader()
    
    uploader.logger.info(f"开始上传任务")
    uploader.logger.info(f"目录: {base_dir}")
    uploader.logger.info(f"线程数: {max_workers}")
    uploader.logger.info(f"检查已存在: {check_exists}")
    uploader.logger.info("-" * 50)
    
    try:
        # 扫描文件
        file_list = uploader.scan_image_files(base_dir)
        
        if not file_list:
            uploader.logger.warning("没有找到图片文件")
            return
        
        # 开始上传
        uploader.upload_files_parallel(file_list, max_workers, check_exists)
        
        # 保存失败日志
        uploader.save_failed_files_log()
        
        # 询问是否重试失败的文件
        if uploader.failed_files:
            retry = input("\n是否重试失败的文件? (y/n): ").lower().strip()
            if retry in ['y', 'yes']:
                uploader.retry_failed_uploads()
                uploader.save_failed_files_log("retry_failed_uploads.txt")
    
    except KeyboardInterrupt:
        uploader.logger.warning("用户中断上传")
        uploader.print_stats()
        uploader.save_failed_files_log("interrupted_uploads.txt")
    
    except Exception as e:
        uploader.logger.error(f"程序执行出错: {e}")
        uploader.print_stats()
        uploader.save_failed_files_log("error_uploads.txt")

if __name__ == "__main__":
    main()
