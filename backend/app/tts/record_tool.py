"""
简单的录音工具
用于收集TTS训练数据
"""

import pyaudio
import wave
import threading
import time
import os
from datetime import datetime
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import queue

class AudioRecorder:
    """音频录制器"""
    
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
        
        stream = self.audio.open(
            format=self.format,
            channels=self.channels,
            rate=self.sample_rate,
            input=True,
            frames_per_buffer=self.chunk_size
        )
        
        while self.is_recording:
            data = stream.read(self.chunk_size)
            self.frames.append(data)
        
        stream.stop_stream()
        stream.close()
    
    def stop_recording(self):
        """停止录音"""
        self.is_recording = False
    
    def save_recording(self, filename):
        """保存录音"""
        wf = wave.open(filename, 'wb')
        wf.setnchannels(self.channels)
        wf.setsampwidth(self.audio.get_sample_size(self.format))
        wf.setframerate(self.sample_rate)
        wf.writeframes(b''.join(self.frames))
        wf.close()
    
    def __del__(self):
        if hasattr(self, 'audio'):
            self.audio.terminate()

class RecordingGUI:
    """录音界面"""
    
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("TTS数据录制工具")
        self.root.geometry("800x600")
        
        self.recorder = AudioRecorder()
        self.current_text_index = 0
        self.texts_to_record = []
        self.output_dir = ""
        self.transcript_lines = []
        
        self.setup_ui()
        
    def setup_ui(self):
        """设置界面"""
        # 主框架
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # 配置行列权重
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        
        # 输出目录选择
        ttk.Label(main_frame, text="输出目录:").grid(row=0, column=0, sticky=tk.W, pady=5)
        self.output_dir_var = tk.StringVar()
        ttk.Entry(main_frame, textvariable=self.output_dir_var, width=50).grid(row=0, column=1, sticky=(tk.W, tk.E), pady=5)
        ttk.Button(main_frame, text="选择", command=self.select_output_dir).grid(row=0, column=2, pady=5)
        
        # 文本列表
        ttk.Label(main_frame, text="录制文本:").grid(row=1, column=0, sticky=(tk.W, tk.N), pady=5)
        
        text_frame = ttk.Frame(main_frame)
        text_frame.grid(row=1, column=1, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=5)
        text_frame.columnconfigure(0, weight=1)
        text_frame.rowconfigure(0, weight=1)
        
        self.text_listbox = tk.Listbox(text_frame, height=10)
        self.text_listbox.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        scrollbar = ttk.Scrollbar(text_frame, orient=tk.VERTICAL, command=self.text_listbox.yview)
        scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))
        self.text_listbox.configure(yscrollcommand=scrollbar.set)
        
        # 文本操作按钮
        text_btn_frame = ttk.Frame(main_frame)
        text_btn_frame.grid(row=2, column=1, columnspan=2, sticky=tk.W, pady=5)
        
        ttk.Button(text_btn_frame, text="加载文本文件", command=self.load_text_file).pack(side=tk.LEFT, padx=5)
        ttk.Button(text_btn_frame, text="添加文本", command=self.add_text).pack(side=tk.LEFT, padx=5)
        ttk.Button(text_btn_frame, text="删除选中", command=self.remove_text).pack(side=tk.LEFT, padx=5)
        
        # 当前录制文本
        ttk.Label(main_frame, text="当前文本:").grid(row=3, column=0, sticky=(tk.W, tk.N), pady=10)
        self.current_text_var = tk.StringVar(value="请先加载或添加录制文本")
        current_text_label = ttk.Label(main_frame, textvariable=self.current_text_var, 
                                     wraplength=500, background="lightyellow", 
                                     padding="10", font=("Arial", 12))
        current_text_label.grid(row=3, column=1, columnspan=2, sticky=(tk.W, tk.E), pady=10)
        
        # 进度信息
        self.progress_var = tk.StringVar(value="进度: 0/0")
        ttk.Label(main_frame, textvariable=self.progress_var).grid(row=4, column=1, sticky=tk.W, pady=5)
        
        # 录音控制
        control_frame = ttk.Frame(main_frame)
        control_frame.grid(row=5, column=1, columnspan=2, pady=20)
        
        self.record_btn = ttk.Button(control_frame, text="开始录音", command=self.toggle_recording)
        self.record_btn.pack(side=tk.LEFT, padx=10)
        
        ttk.Button(control_frame, text="播放录音", command=self.play_recording).pack(side=tk.LEFT, padx=10)
        ttk.Button(control_frame, text="保存并下一个", command=self.save_and_next).pack(side=tk.LEFT, padx=10)
        ttk.Button(control_frame, text="跳过", command=self.skip_current).pack(side=tk.LEFT, padx=10)
        
        # 状态显示
        self.status_var = tk.StringVar(value="准备就绪")
        status_label = ttk.Label(main_frame, textvariable=self.status_var, font=("Arial", 10))
        status_label.grid(row=6, column=1, columnspan=2, pady=10)
        
        # 录音状态
        self.recording_status_var = tk.StringVar(value="")
        recording_status_label = ttk.Label(main_frame, textvariable=self.recording_status_var, 
                                         foreground="red", font=("Arial", 12, "bold"))
        recording_status_label.grid(row=7, column=1, columnspan=2, pady=5)
        
        # 快捷键绑定
        self.root.bind('<space>', lambda e: self.toggle_recording())
        self.root.bind('<Return>', lambda e: self.save_and_next())
        self.root.bind('<Right>', lambda e: self.skip_current())
        
        # 设置焦点
        self.root.focus_set()
        
        # 加载默认文本
        self.load_default_texts()
    
    def select_output_dir(self):
        """选择输出目录"""
        directory = filedialog.askdirectory()
        if directory:
            self.output_dir = directory
            self.output_dir_var.set(directory)
            
            # 创建必要的子目录
            os.makedirs(os.path.join(directory, 'wavs'), exist_ok=True)
    
    def load_text_file(self):
        """加载文本文件"""
        filename = filedialog.askopenfilename(
            title="选择文本文件",
            filetypes=[("文本文件", "*.txt"), ("所有文件", "*.*")]
        )
        
        if filename:
            try:
                with open(filename, 'r', encoding='utf-8') as f:
                    texts = [line.strip() for line in f if line.strip()]
                
                self.texts_to_record = texts
                self.update_text_listbox()
                self.current_text_index = 0
                self.update_current_text()
                self.status_var.set(f"加载了 {len(texts)} 个文本")
                
            except Exception as e:
                messagebox.showerror("错误", f"无法加载文件: {e}")
    
    def add_text(self):
        """添加单个文本"""
        dialog = tk.Toplevel(self.root)
        dialog.title("添加文本")
        dialog.geometry("400x200")
        
        ttk.Label(dialog, text="请输入要录制的文本:").pack(pady=10)
        
        text_var = tk.StringVar()
        entry = ttk.Entry(dialog, textvariable=text_var, width=50)
        entry.pack(pady=5)
        entry.focus()
        
        def add_and_close():
            text = text_var.get().strip()
            if text:
                self.texts_to_record.append(text)
                self.update_text_listbox()
                if self.current_text_index >= len(self.texts_to_record):
                    self.current_text_index = len(self.texts_to_record) - 1
                self.update_current_text()
                dialog.destroy()
        
        ttk.Button(dialog, text="添加", command=add_and_close).pack(pady=10)
        entry.bind('<Return>', lambda e: add_and_close())
    
    def remove_text(self):
        """删除选中的文本"""
        selection = self.text_listbox.curselection()
        if selection:
            index = selection[0]
            del self.texts_to_record[index]
            self.update_text_listbox()
            
            if self.current_text_index >= len(self.texts_to_record):
                self.current_text_index = max(0, len(self.texts_to_record) - 1)
            self.update_current_text()
    
    def update_text_listbox(self):
        """更新文本列表"""
        self.text_listbox.delete(0, tk.END)
        for i, text in enumerate(self.texts_to_record):
            prefix = "✓ " if i < self.current_text_index else "  "
            self.text_listbox.insert(tk.END, f"{prefix}{i+1:3d}. {text}")
    
    def update_current_text(self):
        """更新当前文本显示"""
        if self.texts_to_record and self.current_text_index < len(self.texts_to_record):
            current_text = self.texts_to_record[self.current_text_index]
            self.current_text_var.set(current_text)
            self.progress_var.set(f"进度: {self.current_text_index + 1}/{len(self.texts_to_record)}")
        else:
            self.current_text_var.set("所有文本录制完成！")
            self.progress_var.set(f"进度: {len(self.texts_to_record)}/{len(self.texts_to_record)}")
    
    def toggle_recording(self):
        """切换录音状态"""
        if not self.output_dir:
            messagebox.showerror("错误", "请先选择输出目录")
            return
        
        if not self.texts_to_record:
            messagebox.showerror("错误", "请先加载或添加录制文本")
            return
        
        if self.current_text_index >= len(self.texts_to_record):
            messagebox.showinfo("完成", "所有文本已录制完成！")
            return
        
        if not self.recorder.is_recording:
            # 开始录音
            self.record_btn.config(text="停止录音")
            self.recording_status_var.set("● 正在录音...")
            self.status_var.set("录音中，按空格键停止")
            
            # 在新线程中录音
            threading.Thread(target=self.recorder.start_recording, daemon=True).start()
        else:
            # 停止录音
            self.recorder.stop_recording()
            self.record_btn.config(text="开始录音")
            self.recording_status_var.set("")
            self.status_var.set("录音完成，可以播放试听")
    
    def play_recording(self):
        """播放录音"""
        if not self.recorder.frames:
            messagebox.showwarning("警告", "没有录音可播放")
            return
        
        # 简单的播放实现（需要额外的音频库支持）
        self.status_var.set("播放功能需要额外的音频库支持")
    
    def save_and_next(self):
        """保存录音并进入下一个"""
        if not self.recorder.frames:
            messagebox.showwarning("警告", "没有录音可保存")
            return
        
        if not self.output_dir:
            messagebox.showerror("错误", "请先选择输出目录")
            return
        
        # 生成文件名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"record_{self.current_text_index+1:03d}_{timestamp}.wav"
        filepath = os.path.join(self.output_dir, 'wavs', filename)
        
        try:
            # 保存音频
            self.recorder.save_recording(filepath)
            
            # 保存转录信息
            current_text = self.texts_to_record[self.current_text_index]
            self.transcript_lines.append(f"{filename}\t{current_text}")
            
            # 保存转录文件
            transcript_path = os.path.join(self.output_dir, 'transcript.txt')
            with open(transcript_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(self.transcript_lines))
            
            self.status_var.set(f"已保存: {filename}")
            
            # 进入下一个
            self.current_text_index += 1
            self.update_current_text()
            self.update_text_listbox()
            
            # 清空录音缓存
            self.recorder.frames = []
            
        except Exception as e:
            messagebox.showerror("错误", f"保存失败: {e}")
    
    def skip_current(self):
        """跳过当前文本"""
        self.current_text_index += 1
        self.update_current_text()
        self.update_text_listbox()
        self.recorder.frames = []
        self.recording_status_var.set("")
        self.status_var.set("已跳过")
    
    def load_default_texts(self):
        """加载默认文本"""
        default_texts = [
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
        
        self.texts_to_record = default_texts
        self.update_text_listbox()
        self.update_current_text()
    
    def run(self):
        """运行界面"""
        # 显示使用说明
        help_text = """
使用说明:
1. 选择输出目录
2. 加载或添加要录制的文本
3. 使用空格键开始/停止录音
4. 使用回车键保存并进入下一个
5. 使用右箭头键跳过当前文本
"""
        messagebox.showinfo("使用说明", help_text)
        
        self.root.mainloop()

if __name__ == "__main__":
    try:
        app = RecordingGUI()
        app.run()
    except ImportError as e:
        print("缺少必要的库，请安装:")
        print("pip install pyaudio")
        print("注意: pyaudio 在某些系统上可能需要额外的系统库支持")
