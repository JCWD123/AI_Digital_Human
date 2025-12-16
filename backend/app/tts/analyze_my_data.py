"""
分析用户录音数据
"""

from data_utils import DatasetAnalyzer
import os

def main():
    print('🔍 开始分析您的录音数据...')
    
    # 设置路径
    transcript_path = '../../data/my_voice/transcript.txt'
    audio_dir = '../../data/my_voice/wavs'
    analysis_dir = '../../data/my_voice/analysis'
    
    # 检查文件是否存在
    if not os.path.exists(transcript_path):
        print(f'❌ 转录文件不存在: {transcript_path}')
        return
    
    if not os.path.exists(audio_dir):
        print(f'❌ 音频目录不存在: {audio_dir}')
        return
    
    try:
        # 创建分析器
        analyzer = DatasetAnalyzer()
        
        # 执行分析
        audio_stats, text_stats = analyzer.analyze_dataset(
            transcript_path,
            audio_dir,
            analysis_dir
        )
        
        print('✅ 数据分析完成！')
        print(f'📊 音频文件数: {audio_stats["valid_files"]}')
        print(f'⏱️ 总时长: {audio_stats["total_duration"]:.1f} 秒 ({audio_stats["total_duration"]/60:.1f} 分钟)')
        print(f'📝 文本总字符数: {text_stats["total_chars"]}')
        print(f'🔤 唯一字符数: {text_stats["unique_chars"]}')
        print(f'🎵 拼音覆盖度: {text_stats["pinyin_coverage"]["unique_pinyins"]} 种拼音')
        
        # 质量评估
        print('\n📋 质量评估:')
        if audio_stats['total_duration'] < 60:
            print('⚠️ 数据量较少，适合快速测试')
        else:
            print('✅ 数据量适中，可以进行训练')
            
        if text_stats['unique_chars'] > 50:
            print('✅ 字符覆盖度良好')
        else:
            print('⚠️ 字符覆盖度较低，建议增加更多样化的文本')
        
        print(f'\n📁 详细报告和图表已保存到: {analysis_dir}')
        
    except Exception as e:
        print(f'❌ 分析过程中出错: {e}')

if __name__ == '__main__':
    main()
