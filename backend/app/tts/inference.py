"""
TTS推理引擎
整合文本处理、模型推理和音频合成
"""

import torch
import numpy as np
import librosa
import soundfile as sf
from .text_processor import ChineseTextProcessor
from .model import Tacotron2, HParams
from .vocoder import GriffinLimVocoder, SimpleVocoder
import os

class TTSEngine:
    """TTS推理引擎"""
    
    def __init__(self, model_path=None, device='cpu'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # 初始化组件
        self.text_processor = ChineseTextProcessor()
        self.hparams = HParams()
        
        # 初始化模型
        self.model = Tacotron2(self.hparams)
        
        # 加载预训练模型（如果存在）
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
        else:
            print("警告: 未找到预训练模型，使用随机初始化的模型")
        
        self.model.to(self.device)
        self.model.eval()
        
        # 初始化声码器
        self.vocoder = GriffinLimVocoder()
        
        print(f"TTS引擎初始化完成，使用设备: {self.device}")
    
    def load_model(self, model_path):
        """加载预训练模型"""
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            if 'state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
            print(f"成功加载模型: {model_path}")
        except Exception as e:
            print(f"加载模型失败: {e}")
    
    def save_model(self, save_path):
        """保存模型"""
        torch.save({
            'state_dict': self.model.state_dict(),
            'hparams': self.hparams.__dict__
        }, save_path)
        print(f"模型已保存到: {save_path}")
    
    def text_to_sequence(self, text):
        """将文本转换为模型输入序列"""
        sequence = self.text_processor.text_to_sequence(text)
        return torch.LongTensor(sequence).unsqueeze(0).to(self.device)
    
    def synthesize_mel(self, text):
        """
        从文本合成mel谱图
        Args:
            text: 输入文本
        Returns:
            mel_spectrogram: mel谱图 numpy array
            alignment: 注意力对齐
        """
        with torch.no_grad():
            # 文本预处理
            sequence = self.text_to_sequence(text)
            
            # 模型推理
            mel_outputs, mel_outputs_postnet, gate_outputs, alignments = \
                self.model.inference(sequence)
            
            # 转换为numpy
            mel_spectrogram = mel_outputs_postnet.squeeze().cpu().numpy()
            alignment = alignments.squeeze().cpu().numpy()
            
            return mel_spectrogram, alignment
    
    def synthesize_audio(self, text, sample_rate=22050):
        """
        从文本合成音频
        Args:
            text: 输入文本
            sample_rate: 采样率
        Returns:
            audio: 音频数据 numpy array
            sample_rate: 采样率
        """
        # 合成mel谱图
        mel_spectrogram, alignment = self.synthesize_mel(text)
        
        # 使用声码器合成音频
        audio = self.vocoder.synthesize(mel_spectrogram)
        
        # 归一化音频
        audio = audio / np.max(np.abs(audio))
        
        return audio, sample_rate
    
    def synthesize_to_file(self, text, output_path, sample_rate=22050):
        """
        从文本合成音频并保存到文件
        Args:
            text: 输入文本
            output_path: 输出文件路径
            sample_rate: 采样率
        """
        # 合成音频
        audio, sr = self.synthesize_audio(text, sample_rate)
        
        # 保存音频文件
        sf.write(output_path, audio, sr)
        
        return output_path
    
    def create_dummy_audio(self, text, output_path, duration=2.0, sample_rate=22050):
        """
        创建虚拟音频文件（用于测试）
        生成一个包含音调变化的测试音频
        """
        # 根据文本长度调整时长
        text_length = len(text.replace(" ", "").replace("，", "").replace("。", "").replace("！", ""))
        duration = max(1.0, text_length * 0.3)  # 每个字符约0.3秒
        
        # 生成时间序列
        t = np.linspace(0, duration, int(sample_rate * duration))
        
        # 创建基础频率序列（模拟语调变化）
        base_freq = 200  # 基础频率
        
        # 为不同的字符创建不同的音调
        audio = np.zeros_like(t)
        char_duration = duration / max(1, text_length)
        
        for i, char in enumerate(text.replace(" ", "").replace("，", "").replace("。", "").replace("！", "")):
            start_idx = int(i * char_duration * sample_rate)
            end_idx = int((i + 1) * char_duration * sample_rate)
            
            if end_idx > len(t):
                end_idx = len(t)
            
            # 根据字符创建不同的频率
            char_freq = base_freq + (hash(char) % 200)  # 200-400Hz范围
            
            # 生成该字符的音调
            char_audio = 0.3 * np.sin(2 * np.pi * char_freq * t[start_idx:end_idx])
            
            # 添加包络（避免突变）
            envelope = np.exp(-3 * np.abs(t[start_idx:end_idx] - (start_idx + end_idx) / 2 / sample_rate))
            char_audio *= envelope
            
            audio[start_idx:end_idx] += char_audio
        
        # 添加一些噪声使其更自然
        audio += 0.05 * np.random.randn(len(audio))
        
        # 归一化
        audio = audio / np.max(np.abs(audio)) * 0.8
        
        # 保存音频
        sf.write(output_path, audio, sample_rate)
        
        return output_path, duration
    
    def get_alignment_info(self, text):
        """
        获取文本对齐信息（用于字幕生成）
        Args:
            text: 输入文本
        Returns:
            alignment_info: 字符级对齐信息
        """
        try:
            # 合成并获取对齐信息
            mel_spectrogram, alignment = self.synthesize_mel(text)
            
            # 处理文本
            clean_text = text.replace(" ", "").replace("，", "").replace("。", "").replace("！", "")
            chars = list(clean_text)
            
            # 计算时间对齐
            total_frames = alignment.shape[1]
            frame_duration = 0.0125  # 假设每帧12.5ms
            
            alignment_info = []
            for i, char in enumerate(chars):
                start_time = i * frame_duration * total_frames / len(chars)
                end_time = (i + 1) * frame_duration * total_frames / len(chars)
                
                alignment_info.append({
                    'word': char,
                    'start': start_time,
                    'end': end_time
                })
            
            return alignment_info
            
        except Exception as e:
            print(f"获取对齐信息失败: {e}")
            # 返回基于时间的简单对齐
            chars = list(text.replace(" ", "").replace("，", "").replace("。", "").replace("！", ""))
            char_duration = 0.3
            
            alignment_info = []
            for i, char in enumerate(chars):
                alignment_info.append({
                    'word': char,
                    'start': i * char_duration,
                    'end': (i + 1) * char_duration
                })
            
            return alignment_info


def test_tts_engine():
    """测试TTS引擎"""
    print("初始化TTS引擎...")
    engine = TTSEngine()
    
    test_text = "你好，我是AI数字人主播！"
    print(f"测试文本: {test_text}")
    
    # 测试文本处理
    sequence = engine.text_to_sequence(test_text)
    print(f"文本序列: {sequence.shape}")
    
    # 测试创建虚拟音频
    output_path = "test_audio.wav"
    audio_path, duration = engine.create_dummy_audio(test_text, output_path)
    print(f"虚拟音频已保存到: {audio_path}")
    print(f"音频时长: {duration:.2f}秒")
    
    # 测试对齐信息
    alignment_info = engine.get_alignment_info(test_text)
    print("对齐信息:")
    for info in alignment_info:
        print(f"  {info['word']}: {info['start']:.2f}s - {info['end']:.2f}s")


if __name__ == "__main__":
    test_tts_engine()
