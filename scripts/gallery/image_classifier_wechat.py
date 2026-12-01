import os
import re
import html
import uuid
import logging
import urllib.request
import urllib.error
import urllib.parse
from shutil import copy2

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim


def download_wechat_images(article_url, target_dir, logger=None):
    """从公众号文章链接抓取所有图片并保存到 target_dir"""
    os.makedirs(target_dir, exist_ok=True)

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    }

    def log(msg, level="info"):
        if logger:
            getattr(logger, level)(msg)
        else:
            print(msg)

    # 1. 抓取文章 HTML
    req = urllib.request.Request(article_url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            page_html = resp.read().decode("utf-8", errors="ignore")
    except Exception as e:
        log(f"无法访问文章链接: {e}", "error")
        return 0

    # 2. 提取图片地址（优先 data-src，兼容 src），过滤 base64 占位图
    image_urls = []
    for attr in ("data-src", "src", "data-backimg", "data-backsrc"):
        for match in re.findall(r'<img[^>]*?' + attr + r'\s*=\s*["\']([^"\']+)["\']', page_html, re.IGNORECASE):
            url = html.unescape(match.strip())
            if url.startswith("data:"):
                continue
            if url and url not in image_urls:
                image_urls.append(url)

    # 兼容 background-image 写法
    for match in re.findall(r'background-image\s*:\s*url\(["\']?([^"\')]+)["\']?\)', page_html, re.IGNORECASE):
        url = html.unescape(match.strip())
        if url.startswith("data:") or url.startswith("http") is False:
            continue
        if url and url not in image_urls:
            image_urls.append(url)

    log(f"从文章中找到 {len(image_urls)} 张图片")

    # 清空 targets 目录
    import shutil
    if os.path.exists(target_dir):
        shutil.rmtree(target_dir)
    os.makedirs(target_dir, exist_ok=True)
    log(f"已清空目标目录: {target_dir}")

    # 3. 逐个下载
    saved = 0
    for idx, url in enumerate(image_urls):
        ext = os.path.splitext(urllib.parse.urlparse(url).path)[1].lower()
        if ext not in (".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"):
            ext = ".jpg"
        filename = f"article_{idx + 1:03d}{ext}"
        filepath = os.path.join(target_dir, filename)

        if os.path.exists(filepath):
            log(f"({idx + 1}/{len(image_urls)}) 已存在，跳过: {filename}")
            saved += 1
            continue

        try:
            req_img = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req_img, timeout=30) as resp_img:
                data = resp_img.read()

            if not data:
                log(f"({idx + 1}/{len(image_urls)}) 图片内容为空: {url}", "warning")
                continue

            with open(filepath, "wb") as f:
                f.write(data)
            log(f"({idx + 1}/{len(image_urls)}) 已下载: {filename}")
            saved += 1
        except Exception as e:
            log(f"({idx + 1}/{len(image_urls)}) 下载失败 {url}: {e}", "warning")

    log(f"下载完成，共保存 {saved} 张图片到 {target_dir}")
    return saved


class CorrectImageClassifier:
    def __init__(self, sample_dir, target_dir, output_dir):
        self.sample_dir = sample_dir
        self.target_dir = target_dir
        self.output_dir = output_dir
        
        # 创建日志记录器
        self.logger = logging.getLogger("ImageClassifier")
        self.logger.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        
        # 控制台日志
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        self.logger.addHandler(ch)
        
        # 确保输出目录存在
        os.makedirs(output_dir, exist_ok=True)
        
        # 重新设置日志
        log_file = os.path.join(self.output_dir, "classification_log.txt")
        fh = logging.FileHandler(log_file, mode='w', encoding='utf-8')
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        fh.setFormatter(formatter)
        self.logger.addHandler(fh)
        
        self.logger.info(f"输出目录已创建: {self.output_dir}")
        
        # 区域坐标：左上x%, 左上y%, 宽度%, 高度%
        self.region_coords = (0, 0, 50, 40)  # (x%, y%, 宽度%, 高度%)
        
        # 预加载样本特征
        self.logger.info(f"开始预加载样本特征，样本目录: {sample_dir}")
        self.sample_features = self._preload_sample_features()
        
        # 动态阈值
        self.similarity_threshold = 0.8
        self.match_history = []

    def _preload_sample_features(self):
        """预加载所有样本图片的特征区域"""
        features = {}
        sample_count = 0
        
        # 检查样本目录是否存在
        if not os.path.exists(self.sample_dir):
            self.logger.error(f"样本目录不存在: {self.sample_dir}")
            return features
            
        # 遍历样本目录
        for root, dirs, files in os.walk(self.sample_dir):
            for file in files:
                if not file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    continue
                    
                sample_path = os.path.join(root, file)
                img = cv2.imread(sample_path)
                if img is None:
                    self.logger.warning(f"无法读取样本图片: {sample_path}")
                    continue
                
                # 获取区域
                region = self._get_region(img)
                if region.size == 0:
                    self.logger.warning(f"样本区域为空: {sample_path}")
                    continue
                
                # 获取类别（使用目录名）
                category = os.path.basename(root)
                if root == self.sample_dir:
                    category = "uncategorized"
                
                # 存储特征
                features[sample_path] = {
                    'region': region,
                    'grayscale': cv2.cvtColor(region, cv2.COLOR_BGR2GRAY),
                    'category': category,
                    'filename': file
                }
                
                sample_count += 1
                
        self.logger.info(f"已预加载 {len(features)} 个样本特征 ({sample_count} 张图片)")
        return features

    def _get_region(self, img):
        """正确获取图像区域：基于原图尺寸百分比"""
        try:
            h, w = img.shape[:2]
            if h == 0 or w == 0:
                raise ValueError("图像尺寸无效")
                
            x_percent, y_percent, width_percent, height_percent = self.region_coords
            
            # 计算实际像素坐标
            x_px = int(w * x_percent / 100)
            y_px = int(h * y_percent / 100)
            width_px = int(w * width_percent / 100)
            height_px = int(w * height_percent / 100)
            
            # 确保区域在图像范围内
            x_end = min(x_px + width_px, w)
            y_end = min(y_px + height_px, h)
            
            # 验证坐标有效性
            if x_px >= w or y_px >= h or width_px <= 0 or height_px <= 0:
                self.logger.warning(f"无效区域坐标: 原始尺寸={w}x{h}, 区域={x_px},{y_px}->{x_end},{y_end}")
                return np.zeros((100, 100, 3), dtype=np.uint8)
            
            region = img[y_px:y_end, x_px:x_end]
            
            # 验证区域尺寸
            if region.size == 0:
                self.logger.warning(f"区域尺寸为0: 原始尺寸={w}x{h}, 区域={x_px},{y_px}->{x_end},{y_end}")
                
            return region
        except Exception as e:
            self.logger.error(f"获取区域错误: {e}")
            # 返回一个空图像作为占位符
            return np.zeros((100, 100, 3), dtype=np.uint8)

    def _calculate_similarity(self, target_region, sample_feature):
        """计算相似度"""
        try:
            target_gray = cv2.cvtColor(target_region, cv2.COLOR_BGR2GRAY)
            sample_gray = sample_feature['grayscale']
            
            # 调整样本灰度图尺寸匹配目标
            if sample_gray.shape != target_gray.shape:
                sample_gray = cv2.resize(sample_gray, 
                                        (target_gray.shape[1], target_gray.shape[0]), 
                                        interpolation=cv2.INTER_AREA)
            
            # 计算SSIM
            score, _ = ssim(target_gray, sample_gray, full=True)
            return max(0, min(score, 1))  # 确保分数在0-1范围内
        except Exception as e:
            self.logger.error(f"相似度计算错误: {e}")
            return 0

    def _auto_adjust_threshold(self):
        """基于历史匹配自动调整阈值"""
        if not self.match_history:
            return self.similarity_threshold
            
        avg_score = sum(self.match_history) / len(self.match_history)
        # 如果近期匹配分数普遍较高，提高阈值减少误匹配
        if avg_score > 0.8:
            new_threshold = min(0.75, self.similarity_threshold + 0.02)
            self.logger.info(f"提高阈值: {self.similarity_threshold} -> {new_threshold}")
            return new_threshold
        # 如果近期匹配分数较低，降低阈值增加召回率
        elif avg_score < 0.65:
            new_threshold = max(0.55, self.similarity_threshold - 0.03)
            self.logger.info(f"降低阈值: {self.similarity_threshold} -> {new_threshold}")
            return new_threshold
        return self.similarity_threshold

    def classify_images(self):
        # 完全清空输出目录
        if os.path.exists(self.output_dir):
            import shutil
            # 先关闭所有日志处理器
            for handler in self.logger.handlers[:]:
                handler.close()
                self.logger.removeHandler(handler)
            
            # 删除整个目录
            shutil.rmtree(self.output_dir)
            self.logger.info(f"已清空输出目录: {self.output_dir}")
        
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 重新设置日志
        log_file = os.path.join(self.output_dir, "classification_log.txt")
        fh = logging.FileHandler(log_file, mode='w', encoding='utf-8')
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        fh.setFormatter(formatter)
        self.logger.addHandler(fh)
        
        self.logger.info(f"输出目录已创建: {self.output_dir}")
        
        image_files = [f for f in os.listdir(self.target_dir) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp', '.gif', '.bmp'))]
        total = len(image_files)
        
        if total == 0:
            self.logger.warning(f"目标目录中没有找到图像文件: {self.target_dir}")
            return
            
        self.logger.info(f"开始处理 {total} 张目标图片...")
        
        for i, img_file in enumerate(image_files):
            target_path = os.path.join(self.target_dir, img_file)
            self.logger.info(f"\n处理 ({i+1}/{total}): {img_file}")
            self._process_image(target_path)

    def _process_image(self, target_path):
        # 读取图像
        target_img = cv2.imread(target_path)
        if target_img is None:
            self.logger.error(f"无法读取图片: {target_path}")
            return
            
        # 获取目标区域
        target_region = self._get_region(target_img)
        
        # 显示区域尺寸信息
        if target_region.size > 0:
            h, w = target_region.shape[:2]
            self.logger.info(f"目标区域尺寸: {w}x{h} (宽x高)")
        else:
            self.logger.warning("目标区域为空")
            return
            
        best_match = None
        max_score = 0
        current_threshold = self._auto_adjust_threshold()
        
        # 与所有预加载样本比较
        for sample_path, feature in self.sample_features.items():
            sample_region = feature['region']
            
            # 跳过无效样本
            if sample_region.size == 0:
                continue
                
            # 计算相似度
            score = self._calculate_similarity(target_region, feature)
            
            if score > max_score:
                max_score = score
                best_match = feature
                self.logger.info(f"当前最佳匹配: {feature['filename']} 分数: {score:.4f}")

        # 记录历史分数
        self.match_history.append(max_score)
        if len(self.match_history) > 10:
            self.match_history.pop(0)
        
        # 处理匹配结果
        if best_match and max_score >= current_threshold:
            category_dir = os.path.join(self.output_dir)
            
            base_name = os.path.splitext(best_match['filename'])[0]
            unique_name = f"{base_name}.jpg"
            output_path = os.path.join(category_dir, unique_name)
            
            # 检查是否文件名已存在，如果存在则添加序号
            counter = 1
            original_output_path = output_path
            while os.path.exists(output_path):
                name_without_ext = os.path.splitext(best_match['filename'])[0]
                unique_name = f"{name_without_ext}_{counter}.jpg"
                output_path = os.path.join(category_dir, unique_name)
                counter += 1
                # 防止无限循环
                if counter > 100:
                    self.logger.error(f"无法生成唯一文件名: {original_output_path}")
                    return
            
            try:
                copy2(target_path, output_path)
                # 验证文件是否成功保存
                if os.path.exists(output_path):
                    if counter > 1:
                        self.logger.info(f"匹配成功(重命名): {best_match['filename']} → {output_path} 分数: {max_score:.4f}")
                    else:
                        self.logger.info(f"匹配成功: {best_match['filename']} → {output_path} 分数: {max_score:.4f}")
                else:
                    self.logger.error(f"文件保存失败: {output_path}")
            except Exception as e:
                self.logger.error(f"文件复制失败: {e}")
        else:
            unrec_dir = os.path.join(self.output_dir)
            os.makedirs(unrec_dir, exist_ok=True)
            
            # 生成唯一文件名避免冲突
            timestamp = str(uuid.uuid4())[:8]
            unique_name = f"未识别_{max_score:.2f}_{timestamp}.jpg"
            output_path = os.path.join(unrec_dir, unique_name)
            
            try:
                copy2(target_path, output_path)
                # 验证文件是否成功保存
                if os.path.exists(output_path):
                    self.logger.warning(f"未匹配到样本，最高分: {max_score:.4f} (阈值: {current_threshold:.2f}) → {output_path}")
                else:
                    self.logger.error(f"未识别文件保存失败: {output_path}")
            except Exception as e:
                self.logger.error(f"未识别文件复制失败: {e}")


if __name__ == "__main__":
    # 配置日志
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    # 等待用户输入公众号文章链接
    print("=" * 50)
    print("公众号文章图片比对工具")
    print("=" * 50)
    article_url = input("请输入公众号文章链接（回车直接退出）: ").strip()

    if not article_url:
        print("未输入链接，程序退出。")
    else:
        # 从文章抓取图片到 targets
        print(f"正在抓取文章图片: {article_url}")
        download_wechat_images(article_url, target_dir="targets")

        # 开始比对
        classifier = CorrectImageClassifier(
            sample_dir="samples/data",  # 样本文件夹路径
            target_dir="targets",  # 待分类图片路径
            output_dir="results"   # 输出结果路径
        )
        classifier.classify_images()
        print("比对完成，结果已保存到 results 目录。")
