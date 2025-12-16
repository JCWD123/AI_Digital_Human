"""
TTS模型训练脚本
用于训练Tacotron2模型
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
import os
from tqdm import tqdm
import matplotlib.pyplot as plt
from .model import Tacotron2, HParams
from .text_processor import ChineseTextProcessor
import librosa
import soundfile as sf

class TTSDataset(Dataset):
    """TTS训练数据集"""
    
    def __init__(self, data_dir, text_processor, max_mel_length=1000):
        self.data_dir = data_dir
        self.text_processor = text_processor
        self.max_mel_length = max_mel_length
        
        # 加载数据列表
        self.data_list = self._load_data_list()
        
    def _load_data_list(self):
        """加载数据列表"""
        data_list = []
        
        # 假设数据格式：文本文件和对应的音频文件
        # text_file: transcript.txt
        # audio_files: *.wav
        
        transcript_file = os.path.join(self.data_dir, 'transcript.txt')
        if not os.path.exists(transcript_file):
            print(f"警告: 未找到转录文件 {transcript_file}")
            return []
        
        with open(transcript_file, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) >= 2:
                    audio_file = parts[0]
                    text = parts[1]
                    
                    audio_path = os.path.join(self.data_dir, 'wavs', audio_file)
                    if os.path.exists(audio_path):
                        data_list.append({
                            'audio_path': audio_path,
                            'text': text
                        })
        
        print(f"加载了 {len(data_list)} 个训练样本")
        return data_list
    
    def __len__(self):
        return len(self.data_list)
    
    def __getitem__(self, idx):
        item = self.data_list[idx]
        
        # 加载音频
        audio, sr = librosa.load(item['audio_path'], sr=22050)
        
        # 计算mel谱图
        mel_spectrogram = librosa.feature.melspectrogram(
            y=audio, sr=sr, n_mels=80, n_fft=1024, 
            hop_length=256, win_length=1024
        )
        mel_spectrogram = librosa.power_to_db(mel_spectrogram)
        
        # 标准化
        mel_spectrogram = (mel_spectrogram + 80) / 80
        
        # 截断或填充
        if mel_spectrogram.shape[1] > self.max_mel_length:
            mel_spectrogram = mel_spectrogram[:, :self.max_mel_length]
        else:
            pad_length = self.max_mel_length - mel_spectrogram.shape[1]
            mel_spectrogram = np.pad(mel_spectrogram, ((0, 0), (0, pad_length)), 'constant')
        
        # 处理文本
        text_sequence = self.text_processor.text_to_sequence(item['text'])
        
        # 创建停止标记
        gate_target = np.zeros(mel_spectrogram.shape[1])
        gate_target[-1] = 1.0  # 最后一帧为停止
        
        return {
            'text': torch.LongTensor(text_sequence),
            'mel': torch.FloatTensor(mel_spectrogram),
            'gate': torch.FloatTensor(gate_target),
            'text_length': len(text_sequence),
            'mel_length': mel_spectrogram.shape[1]
        }

def collate_fn(batch):
    """批处理整理函数"""
    # 获取批次中的最大长度
    max_text_len = max([item['text_length'] for item in batch])
    max_mel_len = max([item['mel_length'] for item in batch])
    
    batch_size = len(batch)
    
    # 初始化张量
    text_padded = torch.zeros(batch_size, max_text_len, dtype=torch.long)
    mel_padded = torch.zeros(batch_size, 80, max_mel_len)
    gate_padded = torch.zeros(batch_size, max_mel_len)
    text_lengths = torch.zeros(batch_size, dtype=torch.long)
    mel_lengths = torch.zeros(batch_size, dtype=torch.long)
    
    for i, item in enumerate(batch):
        text = item['text']
        mel = item['mel']
        gate = item['gate']
        
        text_padded[i, :text.size(0)] = text
        mel_padded[i, :, :mel.size(1)] = mel
        gate_padded[i, :gate.size(0)] = gate
        text_lengths[i] = item['text_length']
        mel_lengths[i] = item['mel_length']
    
    return (text_padded, text_lengths, mel_padded, gate_padded, mel_lengths)

class TTSLoss(nn.Module):
    """TTS损失函数"""
    
    def __init__(self):
        super(TTSLoss, self).__init__()
        self.mse_loss = nn.MSELoss()
        self.bce_loss = nn.BCEWithLogitsLoss()
    
    def forward(self, model_output, targets):
        mel_target, gate_target = targets
        mel_out, mel_out_postnet, gate_out, _ = model_output
        
        # Mel谱图损失
        mel_loss = self.mse_loss(mel_out, mel_target) + \
                  self.mse_loss(mel_out_postnet, mel_target)
        
        # 停止标记损失
        gate_loss = self.bce_loss(gate_out, gate_target)
        
        return mel_loss + gate_loss, mel_loss, gate_loss

class TTSTrainer:
    """TTS训练器"""
    
    def __init__(self, model, train_loader, val_loader, device='cpu'):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        # 优化器和损失函数
        self.optimizer = optim.Adam(model.parameters(), lr=1e-3)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=10, gamma=0.5)
        self.criterion = TTSLoss()
        
        # 训练历史
        self.train_losses = []
        self.val_losses = []
    
    def train_epoch(self):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        
        pbar = tqdm(self.train_loader, desc="Training")
        for batch in pbar:
            text_padded, text_lengths, mel_padded, gate_padded, mel_lengths = batch
            
            # 移动到设备
            text_padded = text_padded.to(self.device)
            text_lengths = text_lengths.to(self.device)
            mel_padded = mel_padded.to(self.device)
            gate_padded = gate_padded.to(self.device)
            mel_lengths = mel_lengths.to(self.device)
            
            # 前向传播
            model_output = self.model((text_padded, text_lengths, mel_padded, 
                                     max(text_lengths), mel_lengths))
            
            # 计算损失
            loss, mel_loss, gate_loss = self.criterion(
                model_output, (mel_padded, gate_padded)
            )
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            
            # 更新进度条
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'mel_loss': f'{mel_loss.item():.4f}',
                'gate_loss': f'{gate_loss.item():.4f}'
            })
        
        avg_loss = total_loss / len(self.train_loader)
        self.train_losses.append(avg_loss)
        
        return avg_loss
    
    def validate(self):
        """验证"""
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation"):
                text_padded, text_lengths, mel_padded, gate_padded, mel_lengths = batch
                
                # 移动到设备
                text_padded = text_padded.to(self.device)
                text_lengths = text_lengths.to(self.device)
                mel_padded = mel_padded.to(self.device)
                gate_padded = gate_padded.to(self.device)
                mel_lengths = mel_lengths.to(self.device)
                
                # 前向传播
                model_output = self.model((text_padded, text_lengths, mel_padded, 
                                         max(text_lengths), mel_lengths))
                
                # 计算损失
                loss, _, _ = self.criterion(model_output, (mel_padded, gate_padded))
                total_loss += loss.item()
        
        avg_loss = total_loss / len(self.val_loader)
        self.val_losses.append(avg_loss)
        
        return avg_loss
    
    def train(self, num_epochs, save_dir='checkpoints'):
        """训练模型"""
        os.makedirs(save_dir, exist_ok=True)
        
        best_val_loss = float('inf')
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            
            # 训练
            train_loss = self.train_epoch()
            
            # 验证
            val_loss = self.validate()
            
            # 更新学习率
            self.scheduler.step()
            
            print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            
            # 保存最佳模型
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                }, os.path.join(save_dir, 'best_model.pth'))
                print(f"保存最佳模型 (val_loss: {val_loss:.4f})")
            
            # 定期保存检查点
            if (epoch + 1) % 10 == 0:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                }, os.path.join(save_dir, f'checkpoint_epoch_{epoch+1}.pth'))
        
        # 绘制训练曲线
        self.plot_training_curves(save_dir)
    
    def plot_training_curves(self, save_dir):
        """绘制训练曲线"""
        plt.figure(figsize=(10, 5))
        
        plt.subplot(1, 1, 1)
        plt.plot(self.train_losses, label='Train Loss')
        plt.plot(self.val_losses, label='Val Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.title('Training Curves')
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'training_curves.png'))
        plt.close()

def create_dummy_dataset(data_dir, num_samples=100):
    """创建虚拟数据集用于测试"""
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(os.path.join(data_dir, 'wavs'), exist_ok=True)
    
    # 创建转录文件
    transcript_lines = []
    
    # 示例文本
    sample_texts = [
        "你好世界",
        "我是AI数字人",
        "今天天气很好",
        "欢迎来到直播间",
        "感谢大家的支持"
    ]
    
    for i in range(num_samples):
        # 随机选择文本
        text = sample_texts[i % len(sample_texts)]
        audio_filename = f"audio_{i:04d}.wav"
        
        # 创建虚拟音频（简单的正弦波）
        duration = 2.0
        sample_rate = 22050
        t = np.linspace(0, duration, int(sample_rate * duration))
        
        # 根据文本创建不同频率的音频
        freq = 200 + (hash(text) % 300)  # 200-500Hz
        audio = 0.3 * np.sin(2 * np.pi * freq * t)
        
        # 添加一些变化
        audio += 0.1 * np.sin(2 * np.pi * freq * 2 * t)
        audio += 0.05 * np.random.randn(len(audio))
        
        # 保存音频
        audio_path = os.path.join(data_dir, 'wavs', audio_filename)
        sf.write(audio_path, audio, sample_rate)
        
        # 添加到转录列表
        transcript_lines.append(f"{audio_filename}\t{text}")
    
    # 保存转录文件
    with open(os.path.join(data_dir, 'transcript.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(transcript_lines))
    
    print(f"创建了 {num_samples} 个虚拟训练样本")

def main():
    """主训练函数"""
    # 配置
    data_dir = 'data/train'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 创建虚拟数据集（用于测试）
    if not os.path.exists(data_dir):
        create_dummy_dataset(data_dir)
    
    # 初始化组件
    text_processor = ChineseTextProcessor()
    hparams = HParams()
    hparams.n_symbols = text_processor.vocab_size
    
    # 创建数据集
    dataset = TTSDataset(data_dir, text_processor)
    
    if len(dataset) == 0:
        print("错误: 没有找到训练数据")
        return
    
    # 分割训练和验证集
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset, batch_size=4, shuffle=True, 
        collate_fn=collate_fn, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=4, shuffle=False, 
        collate_fn=collate_fn, num_workers=0
    )
    
    # 创建模型
    model = Tacotron2(hparams).to(device)
    
    # 创建训练器
    trainer = TTSTrainer(model, train_loader, val_loader, device)
    
    # 开始训练
    print(f"开始训练，使用设备: {device}")
    print(f"训练样本数: {len(train_dataset)}")
    print(f"验证样本数: {len(val_dataset)}")
    
    trainer.train(num_epochs=50)

if __name__ == "__main__":
    main()
