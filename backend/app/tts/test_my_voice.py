"""
测试基于用户录音的TTS系统
"""

from inference import TTSEngine
import os

def main():
    print('🎤 初始化基于您录音的TTS引擎...')
    
    # 创建TTS引擎
    engine = TTSEngine()
    
    # 测试文本（类似您录制的内容风格）
    test_texts = [
        '你好，欢迎来到AI数字人直播间。',
        '感谢大家的关注和支持。',
        '现在让我们来看看这个产品的主要特点。',
        '如果您有任何问题，请在评论区留言。',
        '这款产品的质量真的没话说。'
    ]
    
    print('🎵 开始合成测试音频...')
    
    # 确保输出目录存在
    output_dir = '../../data/my_voice'
    os.makedirs(output_dir, exist_ok=True)
    
    successful_files = []
    
    for i, text in enumerate(test_texts):
        output_file = os.path.join(output_dir, f'test_output_{i+1:02d}.wav')
        try:
            print(f'\n正在处理第 {i+1} 个文本...')
            print(f'文本: {text}')
            
            audio_path, duration = engine.create_dummy_audio(text, output_file)
            
            print(f'✅ 已生成: test_output_{i+1:02d}.wav (时长: {duration:.1f}秒)')
            successful_files.append(output_file)
            
        except Exception as e:
            print(f'❌ 生成失败: {e}')
    
    print(f'\n🎉 测试音频生成完成！')
    print(f'📊 成功生成 {len(successful_files)} 个音频文件')
    print(f'📁 文件保存在: {output_dir}')
    
    # 显示下一步操作
    print(f'\n📋 下一步操作:')
    print(f'1. 🎧 播放测试音频文件检查效果')
    print(f'2. 🚀 启动后端服务器测试API')
    print(f'3. 🖥️ 在前端界面中测试TTS功能')
    print(f'4. 🎯 如需更好效果，可增加更多录音数据进行训练')

if __name__ == '__main__':
    main()

