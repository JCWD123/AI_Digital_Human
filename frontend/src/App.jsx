import React, { useState } from 'react';
import { ttsRequest, batchRequest } from './api';

export default function App() {
  const [text, setText] = useState("你好，我是AI数字人主播！");
  const [audioUrl, setAudioUrl] = useState(null);
  const [batchResult, setBatchResult] = useState(null);

  const handleTTS = async () => {
    const res = await ttsRequest(text);
    setAudioUrl(res.audio_url);
  };

  const handleBatch = async () => {
    const res = await batchRequest([
      { text: "你好，世界！" },
      { text: "今天是美好的一天。" }
    ]);
    setBatchResult(res.task_id);
  };

  return (
    <div style={{ padding: '20px' }}>
      <h1>AI 数字人主播 Demo</h1>
      <textarea value={text} onChange={e => setText(e.target.value)} rows={4} cols={50}/>
      <br/>
      <button onClick={handleTTS}>生成语音</button>
      {audioUrl && <audio controls src={audioUrl} />}
      <br/><br/>
      <button onClick={handleBatch}>批量生成任务</button>
      {batchResult && <p>任务已提交，任务ID: {batchResult}</p>}
    </div>
  );
}
