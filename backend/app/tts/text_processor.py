"""
中文文本预处理模块
处理中文文本到音素的转换
"""

import jieba
from pypinyin import lazy_pinyin, Style
import re
import torch

class ChineseTextProcessor:
    def __init__(self):
        # 定义音素映射表
        self.phone_to_id = {
            'PAD': 0, 'UNK': 1, 'SIL': 2,  # 特殊符号
            # 声母
            'b': 3, 'p': 4, 'm': 5, 'f': 6, 'd': 7, 't': 8, 'n': 9, 'l': 10,
            'g': 11, 'k': 12, 'h': 13, 'j': 14, 'q': 15, 'x': 16,
            'zh': 17, 'ch': 18, 'sh': 19, 'r': 20, 'z': 21, 'c': 22, 's': 23,
            'y': 24, 'w': 25,
            # 韵母
            'a': 26, 'o': 27, 'e': 28, 'i': 29, 'u': 30, 'v': 31,
            'ai': 32, 'ei': 33, 'ui': 34, 'ao': 35, 'ou': 36, 'iu': 37,
            'ie': 38, 've': 39, 'er': 40,
            'an': 41, 'en': 42, 'in': 43, 'un': 44, 'vn': 45,
            'ang': 46, 'eng': 47, 'ing': 48, 'ong': 49,
            # 声调
            '1': 50, '2': 51, '3': 52, '4': 53, '5': 54  # 1-4声调，5为轻声
        }
        
        self.id_to_phone = {v: k for k, v in self.phone_to_id.items()}
        self.vocab_size = len(self.phone_to_id)
    
    def text_to_pinyin(self, text):
        """将中文文本转换为拼音"""
        # 清理文本
        text = re.sub(r'[^\u4e00-\u9fff，。！？、]', '', text)
        
        # 分词
        words = jieba.lcut(text)
        
        # 转换为拼音
        pinyins = []
        for word in words:
            if word in ['，', '。', '！', '？', '、']:
                pinyins.append('SIL')  # 标点符号转为静音
            else:
                word_pinyins = lazy_pinyin(word, style=Style.TONE3)
                pinyins.extend(word_pinyins)
        
        return pinyins
    
    def pinyin_to_phones(self, pinyins):
        """将拼音转换为音素序列"""
        phones = []
        
        for pinyin in pinyins:
            if pinyin == 'SIL':
                phones.append('SIL')
                continue
                
            # 提取声调
            tone = '5'  # 默认轻声
            for t in ['1', '2', '3', '4']:
                if t in pinyin:
                    tone = t
                    pinyin = pinyin.replace(t, '')
                    break
            
            # 分解声母和韵母
            initials, finals = self._split_pinyin(pinyin)
            
            if initials:
                phones.append(initials)
            if finals:
                phones.append(finals)
            phones.append(tone)
        
        return phones
    
    def _split_pinyin(self, pinyin):
        """分解拼音为声母和韵母"""
        # 声母列表（按长度排序，优先匹配长的）
        initials_list = ['zh', 'ch', 'sh', 'b', 'p', 'm', 'f', 'd', 't', 'n', 'l',
                        'g', 'k', 'h', 'j', 'q', 'x', 'r', 'z', 'c', 's', 'y', 'w']
        
        initials = ''
        finals = pinyin
        
        for initial in initials_list:
            if pinyin.startswith(initial):
                initials = initial
                finals = pinyin[len(initial):]
                break
        
        # 如果没有韵母，可能是单独的韵母
        if not finals and not initials:
            finals = pinyin
            
        return initials, finals
    
    def text_to_sequence(self, text):
        """将文本转换为音素ID序列"""
        pinyins = self.text_to_pinyin(text)
        phones = self.pinyin_to_phones(pinyins)
        
        # 转换为ID
        sequence = []
        for phone in phones:
            if phone in self.phone_to_id:
                sequence.append(self.phone_to_id[phone])
            else:
                sequence.append(self.phone_to_id['UNK'])
        
        return sequence
    
    def sequence_to_text(self, sequence):
        """将音素ID序列转换回文本（用于调试）"""
        phones = [self.id_to_phone.get(id, 'UNK') for id in sequence]
        return ' '.join(phones)


def test_text_processor():
    """测试文本处理器"""
    processor = ChineseTextProcessor()
    
    test_text = "你好，我是AI数字人主播！"
    print(f"原始文本: {test_text}")
    
    pinyins = processor.text_to_pinyin(test_text)
    print(f"拼音: {pinyins}")
    
    phones = processor.pinyin_to_phones(pinyins)
    print(f"音素: {phones}")
    
    sequence = processor.text_to_sequence(test_text)
    print(f"音素ID序列: {sequence}")
    
    reconstructed = processor.sequence_to_text(sequence)
    print(f"重构音素: {reconstructed}")


if __name__ == "__main__":
    test_text_processor()
