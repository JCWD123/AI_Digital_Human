# 🎤 AI Digital Human - 智能数字人语音合成系统

一个基于深度学习的端到端中文语音合成（TTS）系统，支持自定义语音训练和实时语音合成，可用于AI数字人、虚拟主播等场景。

## ✨ 功能特性

- 🎯 **自定义语音训练**: 支持使用自己的录音数据训练专属语音模型
- 🚀 **实时语音合成**: 基于FastAPI的高性能API服务，支持实时文本转语音
- 🎨 **Web界面**: 提供友好的React前端界面，方便交互和测试
- 📊 **数据管理**: 完整的数据预处理、分析和组织工具
- 🔧 **录音工具**: 内置录音工具，方便收集训练数据
- 📈 **训练监控**: 支持训练过程可视化和模型检查点保存
- 🌐 **批量处理**: 支持批量文本转语音任务，使用Celery异步处理

## 🛠️ 技术栈

### 后端
- **框架**: FastAPI
- **深度学习**: PyTorch
- **音频处理**: librosa, soundfile
- **中文处理**: jieba, pypinyin
- **异步任务**: Celery + Redis
- **API服务**: Uvicorn

### 前端
- **框架**: React 18
- **构建工具**: Webpack 5
- **HTTP客户端**: Axios

## 📁 项目结构

```
ai_digital_human/
├── backend/                 # 后端服务
│   ├── app/
│   │   ├── main.py         # FastAPI主应用
│   │   ├── models.py        # 数据模型
│   │   ├── tasks.py         # Celery异步任务
│   │   └── tts/             # TTS核心模块
│   │       ├── model.py     # 神经网络模型
│   │       ├── train.py     # 模型训练脚本
│   │       ├── inference.py # 推理引擎
│   │       ├── data_utils.py # 数据处理工具
│   │       ├── record_tool.py # 录音工具
│   │       └── ...
│   ├── data/               # 训练数据目录
│   │   └── my_voice/       # 用户语音数据
│   ├── static/             # 生成的音频文件
│   └── requirements.txt    # Python依赖
├── frontend/               # 前端应用
│   ├── src/
│   │   ├── App.jsx         # 主组件
│   │   ├── api.js          # API调用
│   │   └── index.js        # 入口文件
│   └── package.json        # Node.js依赖
└── README.md              # 项目文档
```

## 🚀 快速开始

### 环境要求

- Python 3.8+
- Node.js 16+
- CUDA (可选，用于GPU加速)
- Redis (用于Celery任务队列)

### 1. 克隆项目

```bash
git clone git@github.com:JCWD123/AI_Digital_Human.git
cd AI_Digital_Human
```

### 2. 后端设置

#### 安装Python依赖

```bash
cd backend
pip install -r app/requirements.txt
```

#### 配置环境

确保已安装以下系统依赖（Ubuntu/WSL）：
```bash
sudo apt-get update
sudo apt-get install -y portaudio19-dev python3-pyaudio
```

### 3. 前端设置

```bash
cd frontend
npm install
```

### 4. 启动服务

#### 启动Redis（用于Celery）

```bash
redis-server
```

#### 启动后端服务

```bash
cd backend
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

#### 启动Celery Worker（可选，用于批量任务）

```bash
cd backend
celery -A app.tasks worker --loglevel=info
```

#### 启动前端服务

```bash
cd frontend
npm start
```

访问 `http://localhost:3000` 即可使用Web界面。

## 📖 使用指南

### 训练自定义语音模型

#### 1. 收集语音数据

使用内置录音工具：
```bash
cd backend/app/tts
python record_tool.py
```

或准备现有录音文件，按以下格式组织：
```
data/my_voice/
├── wavs/
│   ├── voice_001.wav
│   ├── voice_002.wav
│   └── ...
└── transcript.txt
```

`transcript.txt` 格式：
```
voice_001.wav	你好，欢迎来到AI数字人直播间。
voice_002.wav	今天我们要为大家介绍最新的科技产品。
```

#### 2. 数据预处理

```bash
cd backend/app/tts
python -c "
from data_utils import DatasetAnalyzer, DataPreprocessor

# 分析数据集
analyzer = DatasetAnalyzer()
analyzer.analyze_dataset(
    '../../data/my_voice/transcript.txt',
    '../../data/my_voice/wavs',
    '../../data/my_voice/analysis'
)

# 预处理音频
preprocessor = DataPreprocessor()
preprocessor.preprocess_audio_directory(
    '../../data/my_voice/wavs_raw',
    '../../data/my_voice/wavs'
)
"
```

#### 3. 训练模型

```bash
cd backend/app/tts
python train.py
```

训练参数可在 `train.py` 中调整：
- 批次大小（batch_size）
- 学习率（learning_rate）
- 训练轮数（epochs）

### 使用API进行语音合成

#### REST API

**单个文本转语音**
```bash
curl -X POST http://localhost:8000/tts \
  -H "Content-Type: application/json" \
  -d '{"text":"你好，我是AI数字人主播！"}'
```

响应：
```json
{
  "audio_url": "http://localhost:8000/static/xxx.wav",
  "subtitles": [
    {"word": "你好", "start": 0.0, "end": 0.5},
    {"word": "，", "start": 0.5, "end": 0.6},
    ...
  ]
}
```

**批量任务**
```bash
curl -X POST http://localhost:8000/batch \
  -H "Content-Type: application/json" \
  -d '[
    {"text": "第一段文本"},
    {"text": "第二段文本"}
  ]'
```

#### Python SDK示例

```python
import requests

# 单个TTS请求
response = requests.post(
    "http://localhost:8000/tts",
    json={"text": "你好，我是AI数字人主播！"}
)
result = response.json()
print(f"音频URL: {result['audio_url']}")
```

## 📚 详细文档

- [TTS快速开始指南](backend/TTS_QUICKSTART.md) - 完整的训练和使用流程
- [数据准备指南](backend/data_preparation_guide.md) - 数据收集和预处理详细说明

## 🎯 主要功能模块

### TTS引擎 (`tts/inference.py`)
- 文本预处理和音素转换
- 神经网络推理
- 音频生成和后处理

### 数据工具 (`tts/data_utils.py`)
- 音频文件预处理
- 转录文件验证
- 数据集统计分析

### 录音工具 (`tts/record_tool.py`)
- 交互式录音界面
- 文本加载和管理
- 录音质量监控

### 训练脚本 (`tts/train.py`)
- 模型训练循环
- 检查点保存
- 训练曲线可视化

## 🔧 配置说明

### 模型配置
在 `backend/app/tts/model.py` 中可以调整：
- 模型架构参数
- 隐藏层维度
- 注意力机制参数

### API配置
在 `backend/app/main.py` 中可以修改：
- CORS设置
- 静态文件路径
- TTS引擎初始化

## 🐛 常见问题

### 1. 录音工具无法启动
```bash
# 安装音频库
pip install pyaudio
# Ubuntu/WSL中需要：
sudo apt-get install portaudio19-dev python3-pyaudio
```

### 2. 训练时内存不足
- 减小批次大小（batch_size）
- 使用梯度累积
- 减少模型参数

### 3. 合成音质不佳
- 检查训练数据质量
- 增加训练数据量（建议5小时以上）
- 调整模型超参数
- 增加训练轮数

### 4. GPU不可用
系统会自动检测并使用CPU，但训练速度会较慢。确保已正确安装CUDA和PyTorch GPU版本。

## 📊 性能优化建议

- **数据质量**: 使用高质量录音设备，保持安静环境
- **训练数据**: 建议至少1小时高质量录音，推荐5小时以上
- **GPU加速**: 使用GPU可显著提升训练和推理速度
- **批量处理**: 使用批量推理可提高吞吐量

## 🤝 贡献指南

欢迎提交Issue和Pull Request！

1. Fork本项目
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'feat: Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启Pull Request

## 📝 许可证

本项目采用 MIT 许可证 - 查看 [LICENSE](LICENSE) 文件了解详情

## 🙏 致谢

感谢所有为本项目做出贡献的开发者和用户！

## 📮 联系方式

如有问题或建议，请通过以下方式联系：
- 提交 [Issue](https://github.com/JCWD123/AI_Digital_Human/issues)
- 发送邮件至项目维护者

---

**注意**: 本项目处于活跃开发中，API和功能可能会有变化。建议查看最新文档和代码更新。

