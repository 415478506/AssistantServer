# import gradio as gr

# def reverse(text):
#     reversed = text[::-1]
#     return reversed

# app = gr.Interface(fn=reverse, inputs="text", outputs=["text"])

# app.launch()


from rich import print
import os
from dotenv import load_dotenv
from openai import OpenAI
from openai.types.chat import ChatCompletionMessage, ChatCompletionMessageParam, ChatCompletion
from openai import APIError

load_dotenv()

app = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL"),
)

SYSTEM_MESSAGE = {"role":"system", "content":"你是一名python工程师"}

MAX_CONTEXT_TOKENS = 500
CURRENT_USER_RESERVED_TOKENS = 200

messages: list = [SYSTEM_MESSAGE.copy()]


def estimate_tokens(history: list) -> int:
    total_chars = 0
    for msg in history:
        content = msg.get("content", "")
        if isinstance(content, str):
            total_chars += len(content)
    return total_chars // 4

def trim_messages(history: list, max_tokens: int) -> list:
    # 系统消息
    system_messages = [item for item in history if item.get("role") == "system"]
    # 其余消息
    other_messages = [item for item in history if item.get("role") != "system"]
    
    kept_messages = []
    for item in reversed(other_messages):
        candidate = [*system_messages, item, *kept_messages]
        if estimate_tokens(candidate) <= max_tokens:
            kept_messages = [item, *kept_messages]
    return [*system_messages, *kept_messages]
    
    
def send_ai(message) -> str|None:
    global messages
    
    current_user_message = [{"role": "user", "content": message}]
    current_user_tokens = estimate_tokens(current_user_message)
    if current_user_tokens > CURRENT_USER_RESERVED_TOKENS:
        print("输入内容超出长度限制，请缩短后重试")
        return None
        
    history_budget = MAX_CONTEXT_TOKENS - CURRENT_USER_RESERVED_TOKENS
    messages = trim_messages(messages, max_tokens=history_budget)
    messages.append(*current_user_message)
    
    try:
        response = app.chat.completions.create(
            model="deepseek-flash", 
            messages=messages,
            max_tokens=MAX_CONTEXT_TOKENS
        )
        print(response)
        response_message = get_message(response)
        if response_message is None:
            messages.pop()
            return None
        # 存储历史会话
        messages.append({"role": "assistant", "content": response_message})
        return response_message
    except APIError as e:
        print("调用出错：", e)
        messages.pop()
        return None
        
def get_message(response: ChatCompletion) -> str | None:
    if len(response.choices) <= 0:
        return None
    return response.choices[0].message.content

def run():

    while True:
        
        user_input = input("用户:").strip()
        if user_input.lower() == "exit":
            break
        if user_input.lower() == "clear":
            messages.clear()
            messages.append(SYSTEM_MESSAGE.copy())
            print("会话已清空")
            continue
        reply_message = send_ai(user_input)
        if reply_message is None:
            continue
        
        print(f"助手: {reply_message}")

if __name__ == "__main__":
    run()
    