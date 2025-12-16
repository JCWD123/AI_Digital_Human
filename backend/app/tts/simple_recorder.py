"""
简化版命令行录音工具
适用于WSL环境，无需图形界面
"""

import pyaudio
import wave
import threading
import time
import os
from datetime import datetime
import sys

class SimpleRecorder:
    """简单录音器"""
    
    def __init__(self, sample_rate=22050, channels=1, chunk_size=1024):
        self.sample_rate = sample_rate
        self.channels = channels
        self.chunk_size = chunk_size
        self.format = pyaudio.paInt16
        
        self.audio = pyaudio.PyAudio()
        self.is_recording = False
        self.frames = []
        
    def start_recording(self):
        """开始录音"""
        self.frames = []
        self.is_recording = True
        
        try:
            stream = self.audio.open(
                format=self.format,
                channels=self.channels,
                rate=self.sample_rate,
                input=True,
                frames_per_buffer=self.chunk_size
            )
            
            print("🔴 录音中... 按回车键停止")
            
            while self.is_recording:
                data = stream.read(self.chunk_size, exception_on_overflow=False)
                self.frames.append(data)
            
            stream.stop_stream()
            stream.close()
            print("⏹️ 录音结束")
            
        except Exception as e:
            print(f"录音错误: {e}")
            self.is_recording = False
    
    def stop_recording(self):
        """停止录音"""
        self.is_recording = False
    
    def save_recording(self, filename):
        """保存录音"""
        if not self.frames:
            print("没有录音数据可保存")
            return False
            
        try:
            wf = wave.open(filename, 'wb')
            wf.setnchannels(self.channels)
            wf.setsampwidth(self.audio.get_sample_size(self.format))
            wf.setframerate(self.sample_rate)
            wf.writeframes(b''.join(self.frames))
            wf.close()
            
            # 计算录音时长
            duration = len(self.frames) * self.chunk_size / self.sample_rate
            print(f"✅ 录音已保存: {filename} (时长: {duration:.2f}秒)")
            return True
            
        except Exception as e:
            print(f"保存失败: {e}")
            return False
    
    def __del__(self):
        if hasattr(self, 'audio'):
            self.audio.terminate()

class CommandLineRecordingTool:
    """命令行录音工具"""
    
    def __init__(self):
        self.recorder = SimpleRecorder()
        self.texts_to_record = []
        self.current_index = 0
        self.output_dir = ""
        self.transcript_lines = []
        
    def load_texts_from_file(self, filename):
        """从文件加载文本"""
        try:
            with open(filename, 'r', encoding='utf-8') as f:
                self.texts_to_record = [line.strip() for line in f if line.strip() and not line.startswith('#')]
            print(f"📖 加载了 {len(self.texts_to_record)} 个文本")
            return True
        except Exception as e:
            print(f"❌ 加载文件失败: {e}")
            return False
    
    def load_default_texts(self):
        """加载默认文本"""
        self.texts_to_record = [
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
        print(f"📖 加载了 {len(self.texts_to_record)} 个默认文本")
    
    def set_output_directory(self, output_dir):
        """设置输出目录"""
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'wavs'), exist_ok=True)
        print(f"📁 输出目录设置为: {output_dir}")
    
    def show_current_text(self):
        """显示当前要录制的文本"""
        if self.current_index < len(self.texts_to_record):
            current_text = self.texts_to_record[self.current_index]
            progress = f"{self.current_index + 1}/{len(self.texts_to_record)}"
            
            print("\n" + "="*60)
            print(f"📝 进度: {progress}")
            print(f"📄 当前文本:")
            print(f"   {current_text}")
            print("="*60)
            return current_text
        else:
            print("\n🎉 恭喜！所有文本录制完成！")
            return None
    
    def record_current_text(self):
        """录制当前文本"""
        current_text = self.show_current_text()
        if not current_text:
            return False
        
        print("\n操作指令:")
        print("  [回车] 开始录音")
        print("  [s] 跳过当前文本")
        print("  [q] 退出程序")
        
        while True:
            choice = input("\n请选择操作: ").strip().lower()
            
            if choice == '' or choice == 'r':
                # 开始录音
                print("\n准备录音，请在3秒后开始朗读...")
                for i in range(3, 0, -1):
                    print(f"{i}...")
                    time.sleep(1)
                
                # 在新线程中开始录音
                recording_thread = threading.Thread(target=self.recorder.start_recording)
                recording_thread.start()
                
                # 等待用户按回车停止录音
                input("按回车键停止录音...")
                self.recorder.stop_recording()
                recording_thread.join()
                
                # 保存录音
                if self.save_current_recording():
                    self.current_index += 1
                    return True
                else:
                    print("录音保存失败，请重试")
                    continue
                    
            elif choice == 's':
                # 跳过
                print("⏭️ 跳过当前文本")
                self.current_index += 1
                return True
                
            elif choice == 'q':
                # 退出
                print("👋 退出录音程序")
                return False
                
            else:
                print("❌ 无效选择，请重新输入")
    
    def save_current_recording(self):
        """保存当前录音"""
        if not self.output_dir:
            print("❌ 请先设置输出目录")
            return False
        
        # 生成文件名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"record_{self.current_index+1:03d}_{timestamp}.wav"
        filepath = os.path.join(self.output_dir, 'wavs', filename)
        
        # 保存音频文件
        if self.recorder.save_recording(filepath):
            # 保存转录信息
            current_text = self.texts_to_record[self.current_index]
            self.transcript_lines.append(f"{filename}\t{current_text}")
            
            # 更新转录文件
            transcript_path = os.path.join(self.output_dir, 'transcript.txt')
            with open(transcript_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(self.transcript_lines))
            
            print(f"📝 转录文件已更新: {transcript_path}")
            return True
        
        return False
    
    def run(self):
        """运行录音程序"""
        print("🎤 AI数字人TTS数据录音工具")
        print("="*50)
        
        # 设置输出目录
        while not self.output_dir:
            output_dir = input("请输入输出目录路径 (直接回车使用 './data/my_voice'): ").strip()
            if not output_dir:
                output_dir = "./data/my_voice"
            self.set_output_directory(output_dir)
        
        # 加载文本
        print("\n文本来源选择:")
        print("  [1] 使用默认文本 (推荐)")
        print("  [2] 从文件加载文本")
        
        while True:
            choice = input("请选择 (1 或 2): ").strip()
            
            if choice == '1':
                self.load_default_texts()
                break
            elif choice == '2':
                filename = input("请输入文本文件路径: ").strip()
                if self.load_texts_from_file(filename):
                    break
            else:
                print("❌ 无效选择，请输入 1 或 2")
        
        if not self.texts_to_record:
            print("❌ 没有可录制的文本")
            return
        
        # 显示录音提示
        print("\n📋 录音须知:")
        print("  • 请在安静的环境中录音")
        print("  • 保持与麦克风15-30cm的距离")
        print("  • 用自然的语速和音调朗读")
        print("  • 每句话录制完成后按回车键停止")
        
        input("\n按回车键开始录音...")
        
        # 开始录音循环
        while self.current_index < len(self.texts_to_record):
            if not self.record_current_text():
                break
        
        # 显示完成信息
        if self.current_index >= len(self.texts_to_record):
            print(f"\n🎉 录音完成！")
            print(f"📁 输出目录: {self.output_dir}")
            print(f"🎵 音频文件: {self.output_dir}/wavs/")
            print(f"📝 转录文件: {self.output_dir}/transcript.txt")
            print(f"📊 总计录制: {len(self.transcript_lines)} 个文件")

def main():
    """主函数"""
    try:
        tool = CommandLineRecordingTool()
        tool.run()
    except KeyboardInterrupt:
        print("\n\n👋 用户中断，程序退出")
    except Exception as e:
        print(f"\n❌ 程序错误: {e}")

if __name__ == "__main__":
    main()
