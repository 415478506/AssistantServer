import json
import logging
import sys
from datetime import datetime
from pathlib import Path

LOG_DIR = Path(__file__).parent / "logs"
LOG_FILE = LOG_DIR / "assistant.jsonl"

_configured = False

# LogRecord 自带的属性，其余属性视为调用方通过 extra=... 传入的结构化字段
_RESERVED_ATTRS = {
    "name", "msg", "args", "levelname", "levelno", "pathname", "filename",
    "module", "exc_info", "exc_text", "stack_info", "lineno", "funcName",
    "created", "msecs", "relativeCreated", "thread", "threadName",
    "processName", "process", "taskName", "message", "asctime",
}


class JsonlFormatter(logging.Formatter):
    """一行一条 JSON：时间、级别、logger、消息、异常堆栈，外加 extra 里的结构化字段。"""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "time": datetime.fromtimestamp(record.created)
            .astimezone()
            .isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        # extra=... 传入的字段平铺进同一条 JSON，便于按字段检索
        for key, value in record.__dict__.items():
            if key not in _RESERVED_ATTRS and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def setup_logging(level: int = logging.INFO) -> None:
    """控制台 + JSONL 文件双输出，接管 uvicorn 自己的 logger。"""
    global _configured
    if _configured:
        return

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    )

    jsonl_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    jsonl_handler.setFormatter(JsonlFormatter())

    handlers = [console_handler, jsonl_handler]

    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    root_logger.handlers = handlers

    # # uvicorn 的 logger 默认 propagate=False 且自带 handler，
    # # 必须逐个替换，启动日志和访问日志才会进 JSONL 文件
    # for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
    #     uvicorn_logger = logging.getLogger(name)
    #     uvicorn_logger.setLevel(level)
    #     uvicorn_logger.handlers = handlers
    #     uvicorn_logger.propagate = False

    _configured = True
