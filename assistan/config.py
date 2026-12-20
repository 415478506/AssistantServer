MAX_CONTEXT_TOKENS = 10000  # 上下文大小
MAX_CONTEXT_USED_TOKENS = 9000  # 预留 1000 空间给模型输出

# OpenAI 客户端超时（秒），按需调整
OPENAI_CONNECT_TIMEOUT = 10.0  # 建连超时
OPENAI_READ_TIMEOUT = 60.0  # 单次读取超时
OPENAI_WRITE_TIMEOUT = 10.0  # 发送超时
OPENAI_POOL_TIMEOUT = 10.0  # 连接池等待超时

# 流式响应空闲超时（秒）：超过该时间没有任何 chunk 产出就中断并返回错误
STREAM_IDLE_TIMEOUT = 20.0
