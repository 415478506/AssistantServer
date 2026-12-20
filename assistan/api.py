import asyncio
import json
import logging
import time
import uuid
from typing import cast

try:
    import httpx
except ImportError:  # openai 3.x 只依赖 httpx2，精简环境里可能没有 httpx
    import httpx2 as httpx  # type: ignore[no-redef]

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse
from openai import APIError
from openai.types.chat import ChatCompletionMessageParam

from assistan.config import STREAM_IDLE_TIMEOUT
from assistan.logging_config import setup_logging
from assistan.servers import sharedServers

# 服务启动（导入应用）时就生效：控制台 + assistan/logs/assistant.jsonl
setup_logging()

# 前端专用的流式服务：端侧持有历史（请求体带全量 messages），
# 服务端不存储任何会话，每次请求无状态转发给 OpenAI，再把原始 chunk 原样透传给浏览器
app = FastAPI(title="Assistant Stream API")

logger = logging.getLogger("assistan.api")


class RequestLogMiddleware:
    """纯 ASGI 中间件：记录 request_id、方法、路径、状态码、耗时与客户端 IP。

    直接包住 ASGI app 而不是用 BaseHTTPMiddleware，这样 await 返回时流式响应已经发送完毕，
    耗时统计才能覆盖整条长连接（BaseHTTPMiddleware 只等到响应头就返回）。
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = {
            key.decode("latin-1").lower(): value.decode("latin-1")
            for key, value in scope.get("headers", [])
        }
        request_id = headers.get("x-request-id") or uuid.uuid4().hex
        client = scope.get("client")
        extra = {
            "request_id": request_id,
            "method": scope.get("method"),
            "path": scope.get("path"),
            "client_ip": client[0] if client else headers.get("x-forwarded-for"),
        }

        # 只有聊天接口需要统计 messages 条数，缓存请求体后再原样回放给下游
        collect_body = scope.get("path") == "/api/chat/stream" and scope.get("method") == "POST"
        body_buffer = bytearray()

        async def receive_wrapper():
            message = await receive()
            if collect_body and message["type"] == "http.request":
                body_buffer.extend(message.get("body", b""))
            return message

        status_code = 500

        async def send_wrapper(message):
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                raw_headers = [
                    (key, value)
                    for key, value in message.get("headers") or []
                    if key.lower() != b"x-request-id"
                ]
                raw_headers.append((b"x-request-id", request_id.encode("latin-1")))
                message["headers"] = raw_headers
            await send(message)

        started = time.perf_counter()
        try:
            await self.app(scope, receive_wrapper, send_wrapper)
        except Exception:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            logger.exception(
                "请求处理异常",
                extra={**extra, "status_code": 500, "duration_ms": duration_ms},
            )
            raise

        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        if collect_body:
            try:
                payload = json.loads(body_buffer)
                messages = payload.get("messages")
                extra["messages_count"] = len(messages) if isinstance(messages, list) else None
            except (json.JSONDecodeError, UnicodeDecodeError):
                extra["messages_count"] = None
        logger.info(
            "请求完成 %s %s -> %s (%.2fms)",
            scope.get("method"),
            scope.get("path"),
            status_code,
            duration_ms,
            extra={**extra, "status_code": status_code, "duration_ms": duration_ms},
        )


# 允许前端页面（本地开发时端口不同）跨域调用
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
# 后添加的中间件在最外层，日志能拿到 CORS 处理后的最终状态码
app.add_middleware(RequestLogMiddleware)


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    # 历史会话由端侧完整持有，每次请求都带上全部 messages
    messages: list[ChatMessage]


# 端侧没带 system 时注入的默认提示
DEFAULT_SYSTEM_PROMPT = (
    "你是一个回答问题的助手，所有回复必须使用 Markdown 格式，并遵守以下排版规则：\n"
    "1. 用 # / ## / ### 表示标题层级，从高到低递进，不跳级。\n"
    "2. 并列内容用无序列表（-），有先后顺序的步骤用有序列表（1.）。\n"
    "3. 代码一律放进围栏代码块，并在围栏后标注语言，如 ```python。\n"
    "4. 关键结论用 **加粗** 标出。\n"
    "5. 不要解释或提及这些排版规则本身。\n"
    "6. 不要添加多余的分隔线、装饰符号或表情。"
)


def sse_data(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False)


@app.get("/api/health")
async def health():
    return {"status": "ok"}


@app.post("/api/chat/stream")
async def chat_stream(body: ChatRequest):
    if not body.messages:
        raise HTTPException(status_code=400, detail="messages 不能为空")

    # 无状态：不读写服务端历史，直接把端侧传来的 messages 转发给模型
    messages = cast(
        list[ChatCompletionMessageParam],
        [msg.model_dump() for msg in body.messages],
    )

    # 端侧没带 system 时补一条默认提示；已带则原样保留、不覆盖
    if not any(msg.role == "system" for msg in body.messages):
        messages.insert(0, {"role": "system", "content": DEFAULT_SYSTEM_PROMPT})
    
    async def event_generator():
                  
        upstream = sharedServers.stream(messages)
        try:
            while True:
                try:
                    # 空闲超时：超过设定时间没有任何 chunk 产出就中断，避免前端无限等待
                    chunk_json = await asyncio.wait_for(
                        anext(upstream), timeout=STREAM_IDLE_TIMEOUT
                    )
                except StopAsyncIteration:
                    break
                except asyncio.TimeoutError:
                    logger.warning(
                        "流式响应空闲超时",
                        extra={
                            "error_code": "timeout",
                            "idle_timeout_seconds": STREAM_IDLE_TIMEOUT,
                        },
                    )
                    yield {
                        "event": "error",
                        "data": sse_data(
                            {
                                "code": "timeout",
                                "message": "模型响应超时，请稍后重试",
                            }
                        ),
                    }
                    break

                # 正常数据：每条 SSE 的 data 就是一个完整 chunk 的 JSON，不带 event 字段
                print(chunk_json)
                yield chunk_json
        except APIError as e:
            # 详细异常只写服务端日志（含完整堆栈），避免把内部错误直接暴露给前端；
            # 异常走独立的 event: error，不混进正常 chunk 数据流
            logger.exception(
                "调用 OpenAI 流式接口失败",
                extra={
                    "error_type": type(e).__name__,
                    # status_code / code 只存在于部分子类（如 APIStatusError），用 getattr 兜底
                    "status_code": getattr(e, "status_code", None),
                    "error_code": getattr(e, "code", None),
                    "error_message": getattr(e, "message", str(e)),
                },
            )
            yield {
                "event": "error",
                "data": sse_data(
                    {
                        "code": "upstream_unavailable",
                        "message": "服务暂时不可用，请稍后重试",
                    }
                ),
            }
        except (asyncio.TimeoutError, httpx.TimeoutException) as e:
            # 流式迭代阶段的读超时可能以裸 httpx.ReadTimeout 抛出，单独兜底
            logger.exception(
                "流式响应超时",
                extra={
                    "error_type": type(e).__name__,
                    "error_code": "timeout",
                    "error_message": str(e),
                },
            )
            yield {
                "event": "error",
                "data": sse_data(
                    {
                        "code": "timeout",
                        "message": "模型响应超时，请稍后重试",
                    }
                ),
            }
        except httpx.HTTPError as e:
            logger.exception(
                "上游 HTTP 异常",
                extra={
                    "error_type": type(e).__name__,
                    "error_code": "upstream_unavailable",
                    "error_message": str(e),
                },
            )
            yield {
                "event": "error",
                "data": sse_data(
                    {
                        "code": "upstream_unavailable",
                        "message": "服务暂时不可用，请稍后重试",
                    }
                ),
            }
        finally:
            # 客户端断开或超时退出时取消上游请求，避免继续消耗额度
            await upstream.aclose()

        yield "[DONE]"

    return EventSourceResponse(
        event_generator(),
        # sse-starlette 4.x 默认分隔符是 \r\n，这里统一改成 \n，
        # 保证每条事件都以空行 \n\n 结尾，客户端按 \n\n 切分即可
        sep="\n",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    import uvicorn

    # log_config=None：不让 uvicorn 加载自己的 handler/格式器，
    # 否则会和 logging_config 的 handler 混用，触发 AccessFormatter 解包报错
    uvicorn.run(
        "assistan.api:app",
        host="0.0.0.0",
        port=8001,
        # log_config=None,
    )
