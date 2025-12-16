"""
录音文件整理工具
将用户录制的音频文件整理成TTS训练格式
"""

import os
import shutil
import librosa
import soundfile as sf
import numpy as np
from datetime import datetime

class RecordingOrganizer:
    """录音文件整理器"""
    
    def __init__(self, source_dir, target_dir, target_sr=22050):
        self.source_dir = source_dir
        self.target_dir = target_dir
        self.target_sr = target_sr
        
        # 创建目标目录
        os.makedirs(target_dir, exist_ok=True)
        os.makedirs(os.path.join(target_dir, 'wavs'), exist_ok=True)
        
    def get_audio_files(self):
        """获取音频文件列表"""
        audio_extensions = ['.wav', '.mp3', '.flac', '.m4a', '.aac']
        audio_files = []
        
        if not os.path.exists(self.source_dir):
            print(f"❌ 源目录不存在: {self.source_dir}")
            return []
        
        for filename in os.listdir(self.source_dir):
            if any(filename.lower().endswith(ext) for ext in audio_extensions):
                audio_files.append(filename)
        
        # 按文件名排序
        audio_files.sort()
        return audio_files
    
    def process_audio_file(self, filename, output_filename):
        """处理单个音频文件"""
        source_path = os.path.join(self.source_dir, filename)
        target_path = os.path.join(self.target_dir, 'wavs', output_filename)
        
        try:
            # 加载音频
            audio, sr = librosa.load(source_path, sr=None)
            print(f"📁 {filename}: 原始采样率 {sr}Hz, 时长 {len(audio)/sr:.2f}秒")
            
            # 重采样到目标采样率
            if sr != self.target_sr:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=self.target_sr)
                print(f"   🔄 重采样到 {self.target_sr}Hz")
            
            # 去除静音
            audio, _ = librosa.effects.trim(audio, top_db=20)
            
            # 归一化
            audio = librosa.util.normalize(audio)
            
            # 检查时长
            duration = len(audio) / self.target_sr
            if duration < 0.5:
                print(f"   ⚠️ 警告: 音频过短 ({duration:.2f}秒)")
            elif duration > 15.0:
                print(f"   ⚠️ 警告: 音频过长 ({duration:.2f}秒)")
            
            # 保存处理后的音频
            sf.write(target_path, audio, self.target_sr)
            print(f"   ✅ 已保存: {output_filename} (时长: {duration:.2f}秒)")
            
            return True, duration
            
        except Exception as e:
            print(f"   ❌ 处理失败: {e}")
            return False, 0
    
    def create_transcript_template(self, audio_files):
        """创建转录模板文件"""
        # 预设的文本样本（与录音对应）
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
            "同学们，今天我们学习一个新的知识点。"
        ]
        
        transcript_lines = []
        
        for i, audio_file in enumerate(audio_files):
            output_filename = f"voice_{i+1:03d}.wav"
            
            # 如果有对应的预设文本，使用预设文本，否则使用占位符
            if i < len(sample_texts):
                text = sample_texts[i]
            else:
                text = f"请在此处填写第{i+1}个音频文件对应的文本内容"
            
            transcript_lines.append(f"{output_filename}\t{text}")
        
        # 保存转录文件
        transcript_path = os.path.join(self.target_dir, 'transcript.txt')
        with open(transcript_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(transcript_lines))
        
        print(f"📝 转录模板已创建: {transcript_path}")
        return transcript_path
    
    def organize_recordings(self):
        """整理录音文件"""
        print("🎤 开始整理录音文件...")
        print(f"📂 源目录: {self.source_dir}")
        print(f"📁 目标目录: {self.target_dir}")
        
        # 获取音频文件
        audio_files = self.get_audio_files()
        
        if not audio_files:
            print("❌ 未找到音频文件")
            return False
        
        print(f"📊 找到 {len(audio_files)} 个音频文件")
        
        # 处理每个音频文件
        successful_files = []
        total_duration = 0
        
        for i, filename in enumerate(audio_files):
            print(f"\n处理文件 {i+1}/{len(audio_files)}: {filename}")
            output_filename = f"voice_{i+1:03d}.wav"
            
            success, duration = self.process_audio_file(filename, output_filename)
            
            if success:
                successful_files.append(output_filename)
                total_duration += duration
        
        # 创建转录模板
        if successful_files:
            self.create_transcript_template(successful_files)
        
        # 生成报告
        self.generate_report(successful_files, total_duration)
        
        return len(successful_files) > 0
    
    def generate_report(self, successful_files, total_duration):
        """生成整理报告"""
        report = f"""
# 录音文件整理报告

## 基本信息
- 整理时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
- 源目录: {self.source_dir}
- 目标目录: {self.target_dir}

## 处理结果
- 成功处理: {len(successful_files)} 个文件
- 总时长: {total_duration:.2f} 秒 ({total_duration/60:.1f} 分钟)
- 平均时长: {total_duration/len(successful_files):.2f} 秒

## 处理后的文件
"""
        
        for filename in successful_files:
            report += f"- {filename}\n"
        
        report += f"""
## 下一步操作
1. 检查并编辑转录文件: {self.target_dir}/transcript.txt
2. 确保每个音频文件都有对应的准确文本
3. 运行数据质量检查: python data_utils.py
4. 开始模型训练: python train.py

## 文件结构
```
{self.target_dir}/
├── wavs/
│   ├── voice_001.wav
│   ├── voice_002.wav
│   └── ...
└── transcript.txt
```
"""
        
        # 保存报告
        report_path = os.path.join(self.target_dir, 'organization_report.md')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"\n📋 整理报告已保存: {report_path}")
        print(f"🎉 整理完成！成功处理 {len(successful_files)} 个文件")
        print(f"⏱️ 总时长: {total_duration:.2f} 秒 ({total_duration/60:.1f} 分钟)")

def main():
    """主函数"""
    print("🎤 录音文件整理工具")
    print("=" * 50)
    
    # 设置路径
    source_dir = "/mnt/c/Users/HP/Documents/wavs"
    target_dir = "../../data/my_voice"
    
    # 检查源目录
    if not os.path.exists(source_dir):
        print(f"❌ 源目录不存在: {source_dir}")
        print("请确认录音文件路径是否正确")
        return
    
    # 创建整理器并执行
    organizer = RecordingOrganizer(source_dir, target_dir)
    success = organizer.organize_recordings()
    
    if success:
        print(f"\n✅ 文件整理成功！")
        print(f"📁 请查看目标目录: {target_dir}")
        print(f"📝 请编辑转录文件: {target_dir}/transcript.txt")
        print(f"🎯 确保每个音频都有对应的准确文本")
    else:
        print(f"\n❌ 文件整理失败")

if __name__ == "__main__":
    main()
