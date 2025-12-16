"""
简单的声码器实现
将mel谱图转换为音频波形
"""

import torch
import torch.nn as nn
import numpy as np
import librosa

class SimpleVocoder(nn.Module):
    """简单的神经声码器"""
    
    def __init__(self, mel_channels=80, hidden_dim=512, n_layers=4):
        super(SimpleVocoder, self).__init__()
        
        self.mel_channels = mel_channels
        self.hidden_dim = hidden_dim
        
        # 上采样层
        self.upsample_layers = nn.ModuleList([
            nn.ConvTranspose1d(mel_channels, hidden_dim, kernel_size=16, stride=8, padding=4),
            nn.ConvTranspose1d(hidden_dim, hidden_dim//2, kernel_size=16, stride=8, padding=4),
            nn.ConvTranspose1d(hidden_dim//2, hidden_dim//4, kernel_size=8, stride=4, padding=2),
            nn.ConvTranspose1d(hidden_dim//4, 1, kernel_size=4, stride=2, padding=1)
        ])
        
        # 激活函数
        self.activation = nn.LeakyReLU(0.2)
    
    def forward(self, mel_spectrogram):
        """
        将mel谱图转换为音频波形
        Args:
            mel_spectrogram: [B, mel_channels, T] mel谱图
        Returns:
            audio: [B, 1, T*hop_length] 音频波形
        """
        x = mel_spectrogram
        
        for layer in self.upsample_layers[:-1]:
            x = self.activation(layer(x))
        
        # 最后一层不使用激活函数
        x = torch.tanh(self.upsample_layers[-1](x))
        
        return x


class GriffinLimVocoder:
    """Griffin-Lim算法声码器（传统方法）"""
    
    def __init__(self, n_fft=1024, hop_length=256, win_length=1024, n_iter=60):
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.n_iter = n_iter
    
    def mel_to_linear(self, mel_spectrogram):
        """将mel谱图转换为线性谱图"""
        # 这里使用简单的线性插值，实际应该使用mel滤波器组的逆变换
        mel_basis = librosa.filters.mel(sr=22050, n_fft=self.n_fft, n_mels=80)
        linear_spec = np.dot(np.linalg.pinv(mel_basis), mel_spectrogram)
        return linear_spec
    
    def griffin_lim(self, spectrogram):
        """Griffin-Lim算法"""
        angles = np.exp(2j * np.pi * np.random.rand(*spectrogram.shape))
        
        for i in range(self.n_iter):
            full = np.abs(spectrogram).astype(np.complex) * angles
            inverse = librosa.istft(full, hop_length=self.hop_length, 
                                  win_length=self.win_length)
            rebuilt = librosa.stft(inverse, n_fft=self.n_fft, 
                                 hop_length=self.hop_length, 
                                 win_length=self.win_length)
            angles = np.exp(1j * np.angle(rebuilt))
        
        full = np.abs(spectrogram).astype(np.complex) * angles
        inverse = librosa.istft(full, hop_length=self.hop_length, 
                              win_length=self.win_length)
        
        return inverse
    
    def synthesize(self, mel_spectrogram):
        """
        从mel谱图合成音频
        Args:
            mel_spectrogram: numpy array [mel_channels, T]
        Returns:
            audio: numpy array [samples]
        """
        # 转换为线性谱图
        linear_spec = self.mel_to_linear(mel_spectrogram)
        
        # 使用Griffin-Lim算法合成音频
        audio = self.griffin_lim(linear_spec)
        
        return audio


def create_test_mel():
    """创建测试用的mel谱图"""
    # 创建一个简单的正弦波mel谱图
    time_steps = 100
    mel_channels = 80
    
    # 创建频率随时间变化的模式
    mel_spec = np.zeros((mel_channels, time_steps))
    
    for t in range(time_steps):
        # 创建一个频率扫描
        freq_center = int(20 + 30 * np.sin(2 * np.pi * t / 50))
        freq_width = 5
        
        for f in range(max(0, freq_center - freq_width), 
                      min(mel_channels, freq_center + freq_width)):
            mel_spec[f, t] = np.exp(-0.5 * ((f - freq_center) / 2) ** 2)
    
    return mel_spec


def test_vocoder():
    """测试声码器"""
    print("测试Griffin-Lim声码器...")
    
    # 创建测试mel谱图
    test_mel = create_test_mel()
    print(f"测试mel谱图形状: {test_mel.shape}")
    
    # 测试Griffin-Lim声码器
    gl_vocoder = GriffinLimVocoder()
    audio = gl_vocoder.synthesize(test_mel)
    print(f"合成音频长度: {len(audio)} 样本")
    print(f"音频时长: {len(audio) / 22050:.2f} 秒")
    
    # 测试神经声码器
    print("\n测试神经声码器...")
    neural_vocoder = SimpleVocoder()
    
    # 转换为tensor
    mel_tensor = torch.FloatTensor(test_mel).unsqueeze(0)  # [1, 80, T]
    
    with torch.no_grad():
        audio_tensor = neural_vocoder(mel_tensor)
    
    audio_neural = audio_tensor.squeeze().numpy()
    print(f"神经声码器音频长度: {len(audio_neural)} 样本")
    print(f"音频时长: {len(audio_neural) / 22050:.2f} 秒")


if __name__ == "__main__":
    test_vocoder()
