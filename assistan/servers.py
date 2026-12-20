import os
import threading
from typing import AsyncGenerator, Optional
from dotenv import load_dotenv
from openai import AsyncOpenAI, Timeout
from openai.types.chat import ChatCompletionMessageParam
from assistan.config import (
    MAX_CONTEXT_TOKENS,
    OPENAI_CONNECT_TIMEOUT,
    OPENAI_POOL_TIMEOUT,
    OPENAI_READ_TIMEOUT,
    OPENAI_WRITE_TIMEOUT,
)

load_dotenv()

open_ai = AsyncOpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL"),
    timeout=Timeout(
        connect=OPENAI_CONNECT_TIMEOUT,
        read=OPENAI_READ_TIMEOUT,
        write=OPENAI_WRITE_TIMEOUT,
        pool=OPENAI_POOL_TIMEOUT,
    ),
)

class Servers:
    _instance: Optional["Servers"] = None
    _lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        # 双重检查锁
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        # 加标记，避免重复初始化
        if hasattr(self, "_inited"):
            return
        self._inited = True

    async def stream(
        self,
        messages: list[ChatCompletionMessageParam]
    ) -> AsyncGenerator[str, None]:
        """产出 OpenAI 流式 chunk 序列化后的 JSON 字符串，保留全部原始字段。"""
        response = await open_ai.chat.completions.create(
            model="deepseek-flash",
            messages=messages,
            max_tokens=MAX_CONTEXT_TOKENS,
            stream=True,
        )
        async for chunk in response:
            yield chunk.model_dump_json()


sharedServers = Servers()
