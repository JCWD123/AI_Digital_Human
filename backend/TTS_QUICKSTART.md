# 🎤 TTS系统快速开始指南

## 📋 目录
1. [环境准备](#环境准备)
2. [数据收集](#数据收集)
3. [数据预处理](#数据预处理)
4. [模型训练](#模型训练)
5. [推理测试](#推理测试)
6. [部署应用](#部署应用)

## 🔧 环境准备

### 1. 安装依赖
```bash
# 在WSL环境中
conda activate ai_digital_human
pip install -r app/requirements.txt
```

### 2. 验证安装
```bash
cd app/tts
python -c "import torch; print('PyTorch版本:', torch.__version__)"
python -c "import librosa; print('librosa安装成功')"
python -c "import jieba; print('jieba安装成功')"
```

## 🎤 数据收集

### 方法1: 使用录音工具（推荐）
```bash
cd app/tts
python record_tool.py
```

**录音工具使用步骤：**
1. 选择输出目录（如：`data/my_voice`）
2. 加载或添加要录制的文本
3. 按空格键开始/停止录音
4. 按回车键保存并进入下一个
5. 重复直到完成所有文本

### 方法2: 准备现有录音
如果您已有录音文件，请按以下格式组织：

```
data/my_voice/
├── wavs/
│   ├── audio_001.wav
│   ├── audio_002.wav
│   └── ...
└── transcript.txt
```

**transcript.txt 格式：**
```
audio_001.wav	你好，欢迎来到AI数字人直播间。
audio_002.wav	今天我们要为大家介绍最新的科技产品。
audio_003.wav	感谢大家的关注和支持，我们下次再见。
```

### 录音质量要求
- **环境**: 安静的室内环境
- **设备**: 质量较好的麦克风
- **距离**: 距离麦克风15-30cm
- **语速**: 自然语速，不要太快
- **音量**: 保持一致的音量
- **情感**: 保持一致的情感状态

## 🔍 数据预处理

### 1. 创建示例数据（测试用）
```bash
cd app/tts
python data_utils.py
```

### 2. 验证数据质量
```bash
cd app/tts
python -c "
from data_utils import TranscriptValidator, DatasetAnalyzer

# 验证转录文件
validator = TranscriptValidator()
issues = validator.validate_transcript_file('../../data/my_voice/transcript.txt', '../../data/my_voice/wavs')
print('验证结果:', issues)

# 分析数据集
analyzer = DatasetAnalyzer()
audio_stats, text_stats = analyzer.analyze_dataset(
    '../../data/my_voice/transcript.txt',
    '../../data/my_voice/wavs',
    '../../data/my_voice/analysis'
)
print('数据集分析完成')
"
```

### 3. 预处理音频文件
```bash
cd app/tts
python -c "
from data_utils import DataPreprocessor

preprocessor = DataPreprocessor()
results = preprocessor.preprocess_audio_directory(
    '../../data/my_voice/wavs_raw',  # 原始音频目录
    '../../data/my_voice/wavs'       # 处理后音频目录
)
print('预处理完成')
"
```

## 🚀 模型训练

### 1. 训练模型
```bash
cd app/tts
python train.py
```

**训练参数说明：**
- 数据目录: `data/train` (可在train.py中修改)
- 批次大小: 4 (可根据GPU内存调整)
- 训练轮数: 50 (可根据需要调整)
- 学习率: 1e-3

### 2. 监控训练进度
训练过程中会生成：
- `checkpoints/best_model.pth`: 最佳模型
- `checkpoints/training_curves.png`: 训练曲线
- 控制台输出显示损失变化

### 3. 训练技巧
- **数据量**: 建议至少1小时高质量录音
- **GPU**: 使用GPU可显著加速训练
- **检查点**: 每10轮保存一次检查点
- **早停**: 如果验证损失不再下降可提前停止

## 🔬 推理测试

### 1. 测试文本处理
```bash
cd app/tts
python -c "
from text_processor import ChineseTextProcessor

processor = ChineseTextProcessor()
test_text = '你好，我是AI数字人主播！'
sequence = processor.text_to_sequence(test_text)
print('文本:', test_text)
print('音素序列:', sequence)
"
```

### 2. 测试TTS引擎
```bash
cd app/tts
python -c "
from inference import TTSEngine

# 初始化引擎
engine = TTSEngine(model_path='checkpoints/best_model.pth')

# 合成音频
test_text = '你好，我是AI数字人主播！'
audio_path = engine.synthesize_to_file(test_text, 'test_output.wav')
print('音频已保存到:', audio_path)
"
```

### 3. 测试API集成
启动后端服务器：
```bash
cd backend
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

然后在浏览器中测试前端界面，或使用curl测试API：
```bash
curl -X POST http://localhost:8000/tts \
  -H "Content-Type: application/json" \
  -d '{"text":"你好，我是AI数字人主播！"}'
```

## 🌐 部署应用

### 1. 更新后端配置
确保 `app/main.py` 中的TTS引擎使用您训练的模型：
```python
# 修改TTS引擎初始化
if not hasattr(app.state, 'tts_engine'):
    app.state.tts_engine = TTSEngine(model_path='checkpoints/best_model.pth')
```

### 2. 启动完整服务
```bash
# 启动后端
cd backend
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# 启动前端（新终端）
cd frontend
npm start
```

### 3. 测试完整流程
1. 打开浏览器访问 `http://localhost:3000`
2. 在文本框中输入要合成的文本
3. 点击"生成语音"按钮
4. 播放生成的音频

## 📊 性能优化建议

### 数据质量
- ✅ 使用高质量录音设备
- ✅ 保持安静的录音环境
- ✅ 录音时保持一致的音量和语速
- ✅ 确保文本转录准确无误

### 模型训练
- ✅ 增加训练数据量（推荐5小时以上）
- ✅ 使用GPU加速训练
- ✅ 调整学习率和批次大小
- ✅ 使用数据增强技术

### 推理优化
- ✅ 使用GPU推理
- ✅ 批量处理多个请求
- ✅ 缓存常用模型
- ✅ 优化声码器性能

## 🐛 常见问题解决

### 1. 录音工具无法启动
```bash
# 安装音频库
pip install pyaudio
# 在Ubuntu/WSL中可能需要：
sudo apt-get install portaudio19-dev python3-pyaudio
```

### 2. 训练时内存不足
- 减小批次大小（batch_size）
- 减少模型参数
- 使用梯度累积

### 3. 合成音质不佳
- 检查训练数据质量
- 增加训练轮数
- 调整模型超参数
- 使用更好的声码器

### 4. 推理速度慢
- 使用GPU推理
- 优化模型结构
- 使用模型量化
- 实现批量推理

## 📚 进阶功能

### 1. 多说话人支持
修改模型以支持多个说话人的音色

### 2. 情感控制
在模型中加入情感标签控制

### 3. 语速控制
实现可调节的语速控制

### 4. 实时推理
优化模型以支持实时语音合成

## 🎯 下一步计划

1. **收集更多数据**: 录制更多高质量音频
2. **优化模型**: 尝试不同的模型架构
3. **改进声码器**: 使用更先进的声码器
4. **部署优化**: 优化推理速度和内存使用
5. **功能扩展**: 添加更多控制参数

---

恭喜！您已经成功搭建了一个完整的TTS系统。现在您可以根据需要定制和优化您的AI数字人语音了！

如有问题，请参考代码注释或联系开发团队。
