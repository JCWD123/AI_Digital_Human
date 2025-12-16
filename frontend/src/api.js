import axios from 'axios';

const API_BASE = "http://localhost:8000";

export async function ttsRequest(text) {
  const res = await axios.post(`${API_BASE}/tts`, { text });
  return res.data;
}

export async function batchRequest(scripts) {
  const res = await axios.post(`${API_BASE}/batch`, scripts);
  return res.data;
}
