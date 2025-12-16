"""
TTS数据准备和预处理工具
"""

import os
import re
import librosa
import soundfile as sf
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import jieba
from pypinyin import lazy_pinyin
import json

class DataPreprocessor:
    """数据预处理器"""
    
    def __init__(self, target_sr=22050, target_db=-20):
        self.target_sr = target_sr
        self.target_db = target_db
    
    def preprocess_audio_file(self, input_path, output_path):
        """预处理单个音频文件"""
        try:
            # 加载音频
            audio, sr = librosa.load(input_path, sr=None)
            
            # 重采样
            if sr != self.target_sr:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=self.target_sr)
            
            # 去除静音
            audio, _ = librosa.effects.trim(audio, top_db=20)
            
            # 归一化到目标音量
            audio = librosa.util.normalize(audio)
            
            # 检查音频长度
            duration = len(audio) / self.target_sr
            if duration < 0.5 or duration > 15.0:
                return False, f"音频时长不合适: {duration:.2f}秒"
            
            # 保存
            sf.write(output_path, audio, self.target_sr)
            return True, f"成功处理，时长: {duration:.2f}秒"
            
        except Exception as e:
            return False, f"处理失败: {str(e)}"
    
    def preprocess_audio_directory(self, input_dir, output_dir):
        """批量预处理音频目录"""
        os.makedirs(output_dir, exist_ok=True)
        
        results = []
        audio_files = [f for f in os.listdir(input_dir) if f.lower().endswith(('.wav', '.mp3', '.flac'))]
        
        for filename in tqdm(audio_files, desc="处理音频文件"):
            input_path = os.path.join(input_dir, filename)
            
            # 确保输出文件是.wav格式
            base_name = os.path.splitext(filename)[0]
            output_filename = f"{base_name}.wav"
            output_path = os.path.join(output_dir, output_filename)
            
            success, message = self.preprocess_audio_file(input_path, output_path)
            results.append({
                'filename': filename,
                'success': success,
                'message': message
            })
        
        # 生成报告
        self._generate_preprocessing_report(results, output_dir)
        return results
    
    def _generate_preprocessing_report(self, results, output_dir):
        """生成预处理报告"""
        successful = [r for r in results if r['success']]
        failed = [r for r in results if not r['success']]
        
        report = f"""
# 音频预处理报告

## 总体统计
- 总文件数: {len(results)}
- 成功处理: {len(successful)}
- 处理失败: {len(failed)}
- 成功率: {len(successful)/len(results)*100:.1f}%

## 成功处理的文件
"""
        
        for result in successful:
            report += f"- {result['filename']}: {result['message']}\n"
        
        if failed:
            report += "\n## 处理失败的文件\n"
            for result in failed:
                report += f"- {result['filename']}: {result['message']}\n"
        
        with open(os.path.join(output_dir, 'preprocessing_report.md'), 'w', encoding='utf-8') as f:
            f.write(report)

class TranscriptValidator:
    """转录文件验证器"""
    
    def __init__(self):
        self.issues = []
    
    def validate_transcript_file(self, transcript_path, audio_dir):
        """验证转录文件"""
        self.issues = []
        
        if not os.path.exists(transcript_path):
            self.issues.append("转录文件不存在")
            return self.issues
        
        with open(transcript_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                
                # 跳过空行和注释
                if not line or line.startswith('#'):
                    continue
                
                self._validate_line(line, line_num, audio_dir)
        
        return self.issues
    
    def _validate_line(self, line, line_num, audio_dir):
        """验证单行转录"""
        parts = line.split('\t')
        
        if len(parts) != 2:
            self.issues.append(f"行 {line_num}: 格式错误，应为 '文件名\\t文本'")
            return
        
        filename, text = parts
        
        # 验证文件名
        if not filename.endswith('.wav'):
            self.issues.append(f"行 {line_num}: 文件名应以.wav结尾")
        
        # 检查文件是否存在
        audio_path = os.path.join(audio_dir, filename)
        if not os.path.exists(audio_path):
            self.issues.append(f"行 {line_num}: 音频文件不存在: {filename}")
        
        # 验证文本
        self._validate_text(text, line_num)
    
    def _validate_text(self, text, line_num):
        """验证文本内容"""
        # 检查长度
        if len(text) < 2:
            self.issues.append(f"行 {line_num}: 文本过短 ({len(text)}字符)")
        elif len(text) > 100:
            self.issues.append(f"行 {line_num}: 文本过长 ({len(text)}字符)")
        
        # 检查字符集
        allowed_chars = re.compile(r'^[\u4e00-\u9fff，。！？、；：""''（）\s]+$')
        if not allowed_chars.match(text):
            invalid_chars = set(text) - set(re.findall(r'[\u4e00-\u9fff，。！？、；：""''（）\s]', text))
            self.issues.append(f"行 {line_num}: 包含不支持的字符: {invalid_chars}")
        
        # 检查是否为空或只有标点
        text_chars = re.sub(r'[，。！？、；：""''（）\s]', '', text)
        if len(text_chars) == 0:
            self.issues.append(f"行 {line_num}: 文本只包含标点符号")

class DatasetAnalyzer:
    """数据集分析器"""
    
    def __init__(self):
        pass
    
    def analyze_dataset(self, transcript_path, audio_dir, output_dir):
        """分析数据集"""
        os.makedirs(output_dir, exist_ok=True)
        
        # 读取转录文件
        data_pairs = []
        with open(transcript_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#'):
                    parts = line.split('\t')
                    if len(parts) == 2:
                        data_pairs.append({
                            'filename': parts[0],
                            'text': parts[1]
                        })
        
        # 分析音频
        audio_stats = self._analyze_audio_files(data_pairs, audio_dir)
        
        # 分析文本
        text_stats = self._analyze_texts(data_pairs)
        
        # 生成报告
        self._generate_analysis_report(audio_stats, text_stats, output_dir)
        
        # 生成可视化图表
        self._generate_visualizations(audio_stats, text_stats, output_dir)
        
        return audio_stats, text_stats
    
    def _analyze_audio_files(self, data_pairs, audio_dir):
        """分析音频文件"""
        durations = []
        sample_rates = []
        missing_files = []
        
        for pair in tqdm(data_pairs, desc="分析音频文件"):
            audio_path = os.path.join(audio_dir, pair['filename'])
            
            if not os.path.exists(audio_path):
                missing_files.append(pair['filename'])
                continue
            
            try:
                audio, sr = librosa.load(audio_path, sr=None)
                duration = len(audio) / sr
                
                durations.append(duration)
                sample_rates.append(sr)
                
            except Exception as e:
                print(f"无法读取音频文件 {pair['filename']}: {e}")
        
        return {
            'total_files': len(data_pairs),
            'valid_files': len(durations),
            'missing_files': missing_files,
            'durations': durations,
            'sample_rates': sample_rates,
            'total_duration': sum(durations),
            'avg_duration': np.mean(durations) if durations else 0,
            'min_duration': min(durations) if durations else 0,
            'max_duration': max(durations) if durations else 0
        }
    
    def _analyze_texts(self, data_pairs):
        """分析文本内容"""
        text_lengths = []
        char_counts = {}
        word_counts = {}
        
        for pair in data_pairs:
            text = pair['text']
            text_lengths.append(len(text))
            
            # 字符统计
            for char in text:
                char_counts[char] = char_counts.get(char, 0) + 1
            
            # 词语统计
            words = jieba.lcut(text)
            for word in words:
                if len(word.strip()) > 0:
                    word_counts[word] = word_counts.get(word, 0) + 1
        
        # 拼音覆盖度分析
        pinyin_coverage = self._analyze_pinyin_coverage(data_pairs)
        
        return {
            'total_texts': len(data_pairs),
            'text_lengths': text_lengths,
            'avg_length': np.mean(text_lengths) if text_lengths else 0,
            'min_length': min(text_lengths) if text_lengths else 0,
            'max_length': max(text_lengths) if text_lengths else 0,
            'total_chars': sum(text_lengths),
            'unique_chars': len(char_counts),
            'char_counts': char_counts,
            'unique_words': len(word_counts),
            'word_counts': word_counts,
            'pinyin_coverage': pinyin_coverage
        }
    
    def _analyze_pinyin_coverage(self, data_pairs):
        """分析拼音覆盖度"""
        all_pinyins = set()
        
        for pair in data_pairs:
            # 提取中文字符
            chinese_chars = re.findall(r'[\u4e00-\u9fff]', pair['text'])
            
            # 转换为拼音
            pinyins = lazy_pinyin(chinese_chars)
            all_pinyins.update(pinyins)
        
        return {
            'unique_pinyins': len(all_pinyins),
            'pinyins': sorted(list(all_pinyins))
        }
    
    def _generate_analysis_report(self, audio_stats, text_stats, output_dir):
        """生成分析报告"""
        report = f"""
# 数据集分析报告

## 音频统计
- 总文件数: {audio_stats['total_files']}
- 有效文件数: {audio_stats['valid_files']}
- 缺失文件数: {len(audio_stats['missing_files'])}
- 总时长: {audio_stats['total_duration']:.2f} 秒 ({audio_stats['total_duration']/3600:.2f} 小时)
- 平均时长: {audio_stats['avg_duration']:.2f} 秒
- 最短时长: {audio_stats['min_duration']:.2f} 秒
- 最长时长: {audio_stats['max_duration']:.2f} 秒

## 文本统计
- 总文本数: {text_stats['total_texts']}
- 总字符数: {text_stats['total_chars']}
- 平均长度: {text_stats['avg_length']:.1f} 字符
- 最短长度: {text_stats['min_length']} 字符
- 最长长度: {text_stats['max_length']} 字符
- 唯一字符数: {text_stats['unique_chars']}
- 唯一词语数: {text_stats['unique_words']}
- 拼音覆盖度: {text_stats['pinyin_coverage']['unique_pinyins']} 种拼音

## 数据质量评估
"""
        
        # 质量评估
        if audio_stats['total_duration'] < 3600:  # 1小时
            report += "- ⚠️ 数据量较少，建议增加更多录音\n"
        elif audio_stats['total_duration'] < 7200:  # 2小时
            report += "- ✅ 数据量适中，可以进行基础训练\n"
        else:
            report += "- ✅ 数据量充足，可以训练高质量模型\n"
        
        if text_stats['unique_chars'] < 1000:
            report += "- ⚠️ 字符覆盖度较低，建议增加文本多样性\n"
        else:
            report += "- ✅ 字符覆盖度良好\n"
        
        if text_stats['pinyin_coverage']['unique_pinyins'] < 200:
            report += "- ⚠️ 拼音覆盖度较低，建议增加语音多样性\n"
        else:
            report += "- ✅ 拼音覆盖度良好\n"
        
        # 缺失文件列表
        if audio_stats['missing_files']:
            report += "\n## 缺失的音频文件\n"
            for filename in audio_stats['missing_files'][:10]:  # 只显示前10个
                report += f"- {filename}\n"
            if len(audio_stats['missing_files']) > 10:
                report += f"- ... 还有 {len(audio_stats['missing_files']) - 10} 个文件\n"
        
        with open(os.path.join(output_dir, 'dataset_analysis.md'), 'w', encoding='utf-8') as f:
            f.write(report)
    
    def _generate_visualizations(self, audio_stats, text_stats, output_dir):
        """生成可视化图表"""
        # 音频时长分布
        if audio_stats['durations']:
            plt.figure(figsize=(12, 8))
            
            plt.subplot(2, 2, 1)
            plt.hist(audio_stats['durations'], bins=30, alpha=0.7, edgecolor='black')
            plt.xlabel('时长 (秒)')
            plt.ylabel('文件数量')
            plt.title('音频时长分布')
            plt.grid(True, alpha=0.3)
            
            # 文本长度分布
            plt.subplot(2, 2, 2)
            plt.hist(text_stats['text_lengths'], bins=30, alpha=0.7, edgecolor='black', color='orange')
            plt.xlabel('文本长度 (字符)')
            plt.ylabel('文本数量')
            plt.title('文本长度分布')
            plt.grid(True, alpha=0.3)
            
            # 字符频率前20
            plt.subplot(2, 2, 3)
            top_chars = sorted(text_stats['char_counts'].items(), key=lambda x: x[1], reverse=True)[:20]
            chars, counts = zip(*top_chars)
            plt.bar(range(len(chars)), counts)
            plt.xlabel('字符')
            plt.ylabel('出现次数')
            plt.title('高频字符 (前20)')
            plt.xticks(range(len(chars)), chars, rotation=45)
            plt.grid(True, alpha=0.3)
            
            # 累计时长
            plt.subplot(2, 2, 4)
            sorted_durations = sorted(audio_stats['durations'])
            cumulative_duration = np.cumsum(sorted_durations) / 3600  # 转换为小时
            plt.plot(range(len(cumulative_duration)), cumulative_duration)
            plt.xlabel('文件索引')
            plt.ylabel('累计时长 (小时)')
            plt.title('累计时长曲线')
            plt.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'dataset_statistics.png'), dpi=300, bbox_inches='tight')
            plt.close()

def create_sample_dataset():
    """创建示例数据集"""
    # 示例文本
    sample_texts = [
        "你好，欢迎来到AI数字人直播间。",
        "今天我们要为大家介绍最新的科技产品。",
        "感谢大家的关注和支持，我们下次再见。",
        "现在让我们来看看这个产品的主要特点。",
        "如果您有任何问题，请在评论区留言。",
        "这款产品的质量真的没话说，我自己都在用。",
        "亲爱的宝贝们，大家好！",
        "现在下单立享八折优惠，机会难得！",
        "有什么问题可以随时私信我哦。",
        "同学们，今天我们学习一个新的知识点。",
        "请大家仔细听讲，这个内容很重要。",
        "让我们通过一个例子来理解这个概念。",
        "大家有没有什么问题要提问的？",
        "课后请完成相关的练习题。",
        "您好，很高兴为您服务。",
        "请问有什么可以帮助您的吗？",
        "我已经为您查询到相关信息。",
        "如果还有其他问题，请随时联系我们。",
        "祝您生活愉快，再见。",
        "人工智能技术正在改变我们的生活方式。"
    ]
    
    # 创建目录
    os.makedirs('data/sample/wavs', exist_ok=True)
    
    # 生成示例音频和转录文件
    transcript_lines = []
    
    for i, text in enumerate(sample_texts):
        filename = f"sample_{i+1:03d}.wav"
        
        # 生成简单的合成音频
        duration = len(text) * 0.15 + 1.0  # 根据文本长度估算时长
        sample_rate = 22050
        t = np.linspace(0, duration, int(sample_rate * duration))
        
        # 根据文本生成不同频率的音频
        base_freq = 200 + (hash(text) % 200)  # 200-400Hz
        audio = 0.3 * np.sin(2 * np.pi * base_freq * t)
        
        # 添加一些变化
        audio += 0.1 * np.sin(2 * np.pi * base_freq * 1.5 * t)
        audio += 0.05 * np.sin(2 * np.pi * base_freq * 0.5 * t)
        
        # 添加包络
        envelope = np.exp(-0.5 * (t - duration/2)**2 / (duration/4)**2)
        audio *= envelope
        
        # 保存音频
        audio_path = os.path.join('data/sample/wavs', filename)
        sf.write(audio_path, audio, sample_rate)
        
        # 添加到转录列表
        transcript_lines.append(f"{filename}\t{text}")
    
    # 保存转录文件
    with open('data/sample/transcript.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(transcript_lines))
    
    print(f"创建了 {len(sample_texts)} 个示例数据文件")
    print("数据保存在 data/sample/ 目录下")

if __name__ == "__main__":
    # 创建示例数据集
    create_sample_dataset()
    
    # 演示数据分析
    analyzer = DatasetAnalyzer()
    audio_stats, text_stats = analyzer.analyze_dataset(
        'data/sample/transcript.txt',
        'data/sample/wavs',
        'data/sample/analysis'
    )
    
    print("数据集分析完成，请查看 data/sample/analysis/ 目录下的报告和图表")
