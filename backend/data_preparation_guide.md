# TTS训练数据准备指南

## 📊 数据集结构

```
data/
├── train/
│   ├── wavs/                    # 音频文件目录
│   │   ├── speaker001_001.wav   # 音频文件
│   │   ├── speaker001_002.wav
│   │   └── ...
│   └── transcript.txt           # 转录文件
├── validation/
│   ├── wavs/
│   └── transcript.txt
└── test/
    ├── wavs/
    └── transcript.txt
```

## 🎤 音频要求

### 技术规格
- **采样率**: 22050 Hz 或 44100 Hz
- **格式**: WAV (16-bit PCM)
- **声道**: 单声道 (mono)
- **时长**: 每个音频片段 1-10 秒
- **音量**: 归一化到 -20dB 到 -3dB

### 录音质量要求
- **背景噪音**: 尽可能安静的环境
- **话筒距离**: 15-30cm
- **语速**: 自然语速，不要过快或过慢
- **情感**: 保持一致的情感状态
- **发音**: 清晰准确的发音

## 📝 文本转录格式

### transcript.txt 格式
```
# 格式：音频文件名 \t 对应文本
speaker001_001.wav	你好，欢迎来到AI数字人直播间。
speaker001_002.wav	今天我们要为大家介绍最新的科技产品。
speaker001_003.wav	感谢大家的关注和支持，我们下次再见。
speaker001_004.wav	现在让我们来看看这个产品的主要特点。
speaker001_005.wav	如果您有任何问题，请在评论区留言。
```

### 文本要求
- **字符集**: 简体中文为主
- **标点符号**: 使用中文标点（，。！？）
- **长度**: 每句话 5-50 个字符
- **内容**: 涵盖不同的语音现象（声母、韵母、声调）

## 🎯 具体样本示例

### 示例1：新闻播报风格
```
news_001.wav	各位观众晚上好，欢迎收看今日新闻。
news_002.wav	据最新消息，人工智能技术取得重大突破。
news_003.wav	专家表示，这项技术将改变我们的生活方式。
news_004.wav	更多详细信息，请关注我们的后续报道。
news_005.wav	感谢您的收看，我们明天同一时间再见。
```

### 示例2：直播带货风格
```
live_001.wav	亲爱的宝贝们，大家好！
live_002.wav	今天给大家推荐一款超级好用的产品。
live_003.wav	现在下单立享八折优惠，机会难得！
live_004.wav	这款产品的质量真的没话说，我自己都在用。
live_005.wav	有什么问题可以随时私信我哦。
```

### 示例3：教育讲解风格
```
edu_001.wav	同学们，今天我们学习一个新的知识点。
edu_002.wav	请大家仔细听讲，这个内容很重要。
edu_003.wav	让我们通过一个例子来理解这个概念。
edu_004.wav	大家有没有什么问题要提问的？
edu_005.wav	课后请完成相关的练习题。
```

### 示例4：客服对话风格
```
service_001.wav	您好，很高兴为您服务。
service_002.wav	请问有什么可以帮助您的吗？
service_003.wav	我已经为您查询到相关信息。
service_004.wav	如果还有其他问题，请随时联系我们。
service_005.wav	祝您生活愉快，再见。
```

## 🔧 数据预处理脚本

### 音频预处理
```python
import librosa
import soundfile as sf
import os
from tqdm import tqdm

def preprocess_audio(input_dir, output_dir, target_sr=22050):
    """预处理音频文件"""
    os.makedirs(output_dir, exist_ok=True)
    
    for filename in tqdm(os.listdir(input_dir)):
        if filename.endswith('.wav'):
            # 加载音频
            audio, sr = librosa.load(os.path.join(input_dir, filename), sr=None)
            
            # 重采样
            if sr != target_sr:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
            
            # 归一化
            audio = librosa.util.normalize(audio)
            
            # 去除静音
            audio, _ = librosa.effects.trim(audio, top_db=20)
            
            # 保存
            output_path = os.path.join(output_dir, filename)
            sf.write(output_path, audio, target_sr)
```

### 文本验证脚本
```python
import re
import jieba

def validate_transcript(transcript_file):
    """验证转录文件"""
    issues = []
    
    with open(transcript_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
                
            parts = line.split('\t')
            if len(parts) != 2:
                issues.append(f"行 {line_num}: 格式错误")
                continue
                
            filename, text = parts
            
            # 检查文件名
            if not filename.endswith('.wav'):
                issues.append(f"行 {line_num}: 文件名应以.wav结尾")
            
            # 检查文本长度
            if len(text) < 5 or len(text) > 50:
                issues.append(f"行 {line_num}: 文本长度不合适 ({len(text)}字符)")
            
            # 检查字符集
            if not re.match(r'^[\u4e00-\u9fff，。！？、]+$', text):
                issues.append(f"行 {line_num}: 包含不支持的字符")
    
    return issues
```

## 📈 数据质量检查清单

### ✅ 音频质量
- [ ] 所有音频文件采样率一致
- [ ] 无明显背景噪音
- [ ] 音量水平适中且一致
- [ ] 无削波或失真
- [ ] 语音清晰可辨

### ✅ 文本质量
- [ ] 转录准确无误
- [ ] 标点符号正确
- [ ] 文本长度适中
- [ ] 覆盖各种语音现象
- [ ] 语言风格一致

### ✅ 数据对齐
- [ ] 每个音频都有对应文本
- [ ] 文件名匹配正确
- [ ] 时长与文本长度匹配
- [ ] 无重复数据

## 🎨 不同音色风格的录制建议

### 1. 专业播音员风格
- **语速**: 中等偏慢 (200-250字/分钟)
- **语调**: 平稳，起伏适中
- **发音**: 标准普通话
- **情感**: 中性，专业

### 2. 亲和力主播风格
- **语速**: 中等 (250-300字/分钟)
- **语调**: 活泼，有变化
- **发音**: 略带亲切感
- **情感**: 热情，友好

### 3. 知性讲解风格
- **语速**: 中等偏慢 (220-270字/分钟)
- **语调**: 平缓，逻辑清晰
- **发音**: 准确，咬字清晰
- **情感**: 理性，耐心

## 💡 录制技巧

### 设备推荐
- **话筒**: 电容式话筒 (如 Audio-Technica AT2020)
- **声卡**: USB音频接口
- **监听**: 封闭式耳机
- **环境**: 录音棚或安静房间

### 录制流程
1. **环境准备**: 选择安静的环境，关闭空调等噪音源
2. **设备调试**: 调整话筒增益，确保音量适中
3. **试录**: 录制几句话测试音质
4. **正式录制**: 按脚本逐句录制
5. **质量检查**: 回放检查音质和发音
6. **文件整理**: 按规范命名和保存

## 📊 推荐数据量

### 最小数据集
- **时长**: 30分钟 - 1小时
- **句子数**: 500-1000句
- **用途**: 概念验证，初步测试

### 标准数据集
- **时长**: 2-5小时
- **句子数**: 2000-5000句
- **用途**: 基础模型训练

### 高质量数据集
- **时长**: 10-20小时
- **句子数**: 8000-15000句
- **用途**: 商业级应用

记住：数据质量比数量更重要！一个小时的高质量录音比十个小时的低质量录音更有价值。
