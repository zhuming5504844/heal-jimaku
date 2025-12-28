"""
Deepgram Speech-to-Text API 客户端
支持同步转录与基础连接测试
"""

import os
import mimetypes
import requests
from typing import Optional, Dict, Any, Tuple
from dataclasses import dataclass


@dataclass
class DeepgramTranscriptionConfig:
    """Deepgram 转录配置"""
    api_key: str
    language: str = "auto"
    model: str = "nova-2"


class DeepgramClient:
    """Deepgram Speech-to-Text API 客户端"""

    DEEPGRAM_API_BASE_URL = "https://api.deepgram.com"

    def __init__(self, signals_forwarder: Optional[Any] = None):
        self._signals = signals_forwarder
        self._session = requests.Session()

    def _emit_log(self, message: str):
        if self._signals:
            if hasattr(self._signals, 'log_message'):
                self._signals.log_message.emit(f"[Deepgram API] {message}")
            elif hasattr(self._signals, 'log_signal'):
                self._signals.log_signal.emit(f"[Deepgram API] {message}")
        else:
            print(f"[Deepgram API] {message}")

    def _emit_progress(self, percent: int):
        if self._signals and hasattr(self._signals, 'progress'):
            self._signals.progress.emit(percent)

    def stop_current_task(self):
        """停止当前的转录任务"""
        self._emit_log("收到停止当前任务的请求")
        try:
            if hasattr(self._session, 'close'):
                self._session.close()
                self._emit_log("已关闭网络会话，取消正在进行的请求")
            self._session = requests.Session()
        except Exception as e:
            self._emit_log(f"停止 Deepgram 任务时发生错误: {e}")

    def _build_request_params(self, config: DeepgramTranscriptionConfig) -> Dict[str, str]:
        params = {
            "model": config.model,
            "punctuate": "true",
            "smart_format": "true"
        }
        if config.language and config.language != "auto":
            params["language"] = config.language
        return params

    def _guess_content_type(self, audio_file_path: str) -> str:
        mime_type, _ = mimetypes.guess_type(audio_file_path)
        return mime_type or "application/octet-stream"

    def transcribe_audio_file(self, audio_file_path: str, config: DeepgramTranscriptionConfig) -> Optional[Dict[str, Any]]:
        """上传音频并同步获取转录结果"""
        if not os.path.exists(audio_file_path):
            self._emit_log(f"音频文件不存在: {audio_file_path}")
            return None

        try:
            self._emit_log("开始使用 Deepgram API 转录音频...")
            self._emit_progress(5)

            url = f"{self.DEEPGRAM_API_BASE_URL}/v1/listen"
            headers = {
                "Authorization": f"Token {config.api_key}",
                "Content-Type": self._guess_content_type(audio_file_path)
            }

            params = self._build_request_params(config)

            with open(audio_file_path, "rb") as audio_file:
                response = self._session.post(
                    url,
                    headers=headers,
                    params=params,
                    data=audio_file,
                    timeout=300
                )

            if response.status_code != 200:
                self._emit_log(f"[Error] 转录失败: HTTP {response.status_code} - {response.text}")
                return None

            self._emit_progress(90)
            result = response.json()
            self._emit_log("Deepgram 转录成功！")
            self._emit_progress(100)
            return result
        except Exception as e:
            self._emit_log(f"[Error] Deepgram 转录过程发生异常: {e}")
            return None

    def test_connection(self, api_key: str) -> Tuple[bool, str]:
        """测试 Deepgram API Key 是否可用"""
        try:
            url = f"{self.DEEPGRAM_API_BASE_URL}/v1/projects"
            headers = {"Authorization": f"Token {api_key}"}
            response = self._session.get(url, headers=headers, timeout=10)
            if response.status_code == 200:
                return True, "Deepgram API Key 可用"
            return False, f"测试失败: HTTP {response.status_code} - {response.text}"
        except Exception as e:
            return False, f"测试连接异常: {e}"
