import json
import os
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable
from datetime import date, datetime
from statistics import mean
from typing import Any
from uuid import uuid4
import logging

import tiktoken
from deepagents import create_deep_agent
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langchain.chat_models import init_chat_model
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field
from starlette.responses import StreamingResponse

YUDAO_BASE_URL = os.getenv("YUDAO_BASE_URL", "http://127.0.0.1:48080/app-api").rstrip("/")
AI_MODEL = os.getenv("AI_MODEL")
AI_MODEL_PROVIDER = os.getenv("AI_MODEL_PROVIDER", "openai")
AI_BASE_URL = os.getenv("AI_BASE_URL") or os.getenv("OPENAI_BASE_URL")
AI_API_KEY = (os.getenv("AI_API_KEY"))
DEFAULT_TENANT_ID = os.getenv("YUDAO_TENANT_ID", "1")
INTERNAL_SECRET = os.getenv("AI_INTERNAL_SECRET", "")


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    conversationId: str | None = None
    history: list[ChatMessage] = Field(default_factory=list)


class ChatResponse(BaseModel):
    conversationId: str
    content: str

app = FastAPI(title="IoT LangGraph Agent")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _json_default(value: Any) -> str:
    return str(value)


def _extract_yudao_data(payload: Any) -> Any:
    """Normalize Yudao CommonResult responses."""
    if isinstance(payload, dict) and "code" in payload:
        code = payload.get("code")
        if code in (0, 200):
            return payload.get("data")
        message = payload.get("msg") or payload.get("message") or payload
        raise RuntimeError(f"Yudao API failed: {message}")
    return payload


def _get_user_config(config: RunnableConfig) -> tuple[str | None, str]:
    configurable = config.get("configurable", {})
    return (
        configurable.get("auth") or os.getenv("YUDAO_AUTHORIZATION"),
        configurable.get("tenant_id") or DEFAULT_TENANT_ID,
    )


def _request_yudao(
        method: str,
        path: str,
        auth: str | None,
        tenant_id: str | None,
        params: dict[str, Any] | None = None,
        body: dict[str, Any] | None = None,
) -> Any:
    if not auth:
        return {
            "error": "missing_authorization",
            "message": "认证错误，请检查是否登陆状态失效！",
        }

    query = f"?{urllib.parse.urlencode(params or {})}" if params else ""
    url = f"{YUDAO_BASE_URL}{path}{query}"
    headers = {
        "Accept": "application/json",
        "tenant-id": tenant_id or DEFAULT_TENANT_ID,
        "Authorization": auth if auth.lower().startswith("bearer ") else f"Bearer {auth}",
    }
    data = None
    if body is not None:
        data = json.dumps(body, ensure_ascii=False, default=_json_default).encode("utf-8")
        headers["Content-Type"] = "application/json; charset=utf-8"
    req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())

    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return {"error": "http_error", "status": exc.code, "body": body}
    except urllib.error.URLError as exc:
        return {"error": "network_error", "message": str(exc.reason)}

    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    return _extract_yudao_data(payload)


def _sse(event: str, data: Any) -> str:
    payload = json.dumps(data, ensure_ascii=False, default=_json_default)
    return f"event: {event}\ndata: {payload}\n\n"


def _check_internal_secret(secret: str | None) -> None:
    if INTERNAL_SECRET and secret != INTERNAL_SECRET:
        raise HTTPException(status_code=403, detail="invalid internal secret")


def _token_encoder():
    try:
        return tiktoken.encoding_for_model(AI_MODEL)
    except KeyError:
        return tiktoken.get_encoding("o200k_base")


def _count_tokens(text: str) -> int:
    return len(_token_encoder().encode(text or ""))


def _clamp_int(value: Any, default: int, min_value: int, max_value: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    return max(min_value, min(parsed, max_value))


def _clean_optional_str(value: str | None, max_length: int = 200) -> str | None:
    if value is None:
        return None
    value = str(value).strip()
    if not value:
        return None
    return value[:max_length]


def get_current_time() -> str:
    """获取当前系统时间。"""
    return json.dumps({
        "current_time": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        "timestamp": int(datetime.now().timestamp()),
        "date": date.today().isoformat()
    }, ensure_ascii=False)


def search_web(query: str, max_results: int = 5) -> str:
    """联网搜索公开网页信息。适用于新闻、时事、最新政策、实时资料或非本系统数据查询。"""
    query = _clean_optional_str(query, 300)
    if not query:
        return json.dumps({"error": "invalid_argument", "message": "搜索关键词不能为空"}, ensure_ascii=False)
    if not os.getenv("TAVILY_API_KEY"):
        return json.dumps(
            {
                "error": "missing_tavily_api_key",
                "message": "缺少 TAVILY_API_KEY，无法联网搜索。",
            },
            ensure_ascii=False,
        )
    try:
        from tavily import TavilyClient
    except ImportError:
        return json.dumps(
            {
                "error": "missing_dependency",
                "message": "缺少 tavily-python 依赖，请先安装 requirements.txt。",
            },
            ensure_ascii=False,
        )

    client = TavilyClient()
    try:
        response = client.search(
            query=f"{date.today().isoformat()} {query}",
            search_depth="advanced",
            max_results=_clamp_int(max_results, 5, 1, 8),
            include_answer=True,
        )
    except Exception as exc:
        return json.dumps({"error": "search_error", "message": str(exc)}, ensure_ascii=False)
    finally:
        close = getattr(client, "close", None)
        if callable(close):
            close()

    results = []
    for item in response.get("results", []):
        if not isinstance(item, dict):
            continue
        results.append(
            {
                "title": item.get("title"),
                "url": item.get("url"),
                "content": item.get("content"),
                "score": item.get("score"),
                "publishedDate": item.get("published_date") or item.get("publishedDate"),
            }
        )
    return json.dumps(
        {
            "query": query,
            "date": date.today().isoformat(),
            "answer": response.get("answer"),
            "results": results,
        },
        ensure_ascii=False,
        default=_json_default,
    )


def get_my_profile(config: RunnableConfig) -> str:
    """查询当前登录用户个人资料。只读；不会修改昵称、邮箱、头像、手机号或密码。"""
    auth, tenant_id = _get_user_config(config)
    data = _request_yudao("GET", "/member/user/get", auth, tenant_id)
    return json.dumps(data, ensure_ascii=False, default=_json_default)


def get_my_device(config: RunnableConfig) -> str:
    """查询当前登录用户绑定的 IoT 设备信息，包括在线状态、设备名称、SN、IP、固件版本。"""
    auth, tenant_id = _get_user_config(config)
    data = _request_yudao("GET", "/iot/terminal/device/my", auth, tenant_id)
    return json.dumps(data, ensure_ascii=False, default=_json_default)


def get_latest_sensor_data(config: RunnableConfig) -> str:
    """查询当前登录用户绑定设备的最新传感器数据，包括温度、湿度、光照、人体检测、久坐分钟数。"""
    auth, tenant_id = _get_user_config(config)
    data = _request_yudao("GET", "/iot/terminal/sensor/latest", auth, tenant_id)
    return json.dumps(data, ensure_ascii=False, default=_json_default)


def get_sensor_history(config: RunnableConfig, range: str = "1h") -> str:
    """查询传感器历史数据。range 只能是 1h、6h、24h、7d，分别表示最近1小时、6小时、24小时、7天。"""
    if range not in {"1h", "6h", "24h", "7d"}:
        range = "1h"
    auth, tenant_id = _get_user_config(config)
    data = _request_yudao("GET", "/iot/terminal/sensor/history", auth, tenant_id, {"range": range})
    return json.dumps(_summarize_sensor_history(data, range), ensure_ascii=False, default=_json_default)


def get_sensor_page(config: RunnableConfig, page_no: int = 1, page_size: int = 20) -> str:
    """分页查询传感器原始记录。page_no 从1开始；page_size 限制为1到50。只读。"""
    auth, tenant_id = _get_user_config(config)
    data = _request_yudao(
        "GET",
        "/iot/terminal/sensor/page",
        auth,
        tenant_id,
        {"pageNo": _clamp_int(page_no, 1, 1, 1000), "pageSize": _clamp_int(page_size, 20, 1, 50)},
    )
    return json.dumps(data, ensure_ascii=False, default=_json_default)


def get_stat_summary(config: RunnableConfig) -> str:
    """查询当前用户首页统计摘要，包括设备绑定/在线状态、今日提醒数、完成数、转发数和最新环境值。"""
    auth, tenant_id = _get_user_config(config)
    data = _request_yudao("GET", "/iot/terminal/stats/summary", auth, tenant_id)
    return json.dumps(data, ensure_ascii=False, default=_json_default)


def get_daily_stats(config: RunnableConfig, days: int = 7) -> str:
    """查询最近 N 天每日统计数据，包括提醒数、完成数、转发数、平均温度、平均湿度、平均光照。"""
    days = max(1, min(int(days or 7), 30))
    auth, tenant_id = _get_user_config(config)
    data = _request_yudao("GET", "/iot/terminal/stats/daily", auth, tenant_id, {"days": days})
    return json.dumps(data, ensure_ascii=False, default=_json_default)


def get_reminder_rules(config: RunnableConfig) -> str:
    """查询当前用户的提醒规则列表，包括久坐、喝水、休息、自定义规则及其启用状态。"""
    auth, tenant_id = _get_user_config(config)
    data = _request_yudao("GET", "/iot/terminal/reminder/list", auth, tenant_id)
    return json.dumps(data, ensure_ascii=False, default=_json_default)


def get_reminder_logs(
        config: RunnableConfig,
        page_no: int = 1,
        page_size: int = 20,
        reminder_type: str | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
) -> str:
    """分页查询提醒日志。可按 reminder_type 和 yyyy-MM-dd HH:mm:ss 格式的起止时间过滤。只读。"""
    params = {
        "pageNo": _clamp_int(page_no, 1, 1, 1000),
        "pageSize": _clamp_int(page_size, 20, 1, 50),
    }
    if _clean_optional_str(reminder_type, 40):
        params["reminderType"] = _clean_optional_str(reminder_type, 40)
    if _clean_optional_str(start_time, 30):
        params["startTime"] = _clean_optional_str(start_time, 30)
    if _clean_optional_str(end_time, 30):
        params["endTime"] = _clean_optional_str(end_time, 30)
    auth, tenant_id = _get_user_config(config)
    data = _request_yudao("GET", "/iot/terminal/reminder/log/page", auth, tenant_id, params)
    return json.dumps(data, ensure_ascii=False, default=_json_default)


def get_forward_rules(config: RunnableConfig) -> str:
    """查询当前用户的通知转发规则列表，包括规则名称、来源应用、关键词、启用状态和动作。只读。"""
    auth, tenant_id = _get_user_config(config)
    data = _request_yudao("GET", "/iot/terminal/forward/rule/list", auth, tenant_id)
    return json.dumps(data, ensure_ascii=False, default=_json_default)


def get_memo_page(
        config: RunnableConfig,
        keyword: str | None = None,
        page_no: int = 1,
        page_size: int = 20,
) -> str:
    """分页查询当前用户备忘录。可按 keyword 搜索；page_size 限制为1到50。只读。"""
    params = {
        "pageNo": _clamp_int(page_no, 1, 1, 1000),
        "pageSize": _clamp_int(page_size, 20, 1, 50),
    }
    if _clean_optional_str(keyword, 80):
        params["keyword"] = _clean_optional_str(keyword, 80)
    auth, tenant_id = _get_user_config(config)
    data = _request_yudao("GET", "/iot/terminal/memo/page", auth, tenant_id, params)
    return json.dumps(data, ensure_ascii=False, default=_json_default)


def create_text_memo(config: RunnableConfig, content: str, tags: str | None = None) -> str:
    """创建一条文本备忘录。只允许新增文本备忘录，不允许上传语音、修改或删除已有备忘录。"""
    content = _clean_optional_str(content, 1000)
    if not content:
        return json.dumps({"error": "invalid_argument", "message": "备忘录内容不能为空"}, ensure_ascii=False)
    auth, tenant_id = _get_user_config(config)
    data = _request_yudao("POST", "/iot/terminal/memo/create",
                          auth, tenant_id,
                          body={"content": content, "tags": _clean_optional_str(tags, 120)})
    return json.dumps(data, ensure_ascii=False, default=_json_default)


def _build_reminder_rule_body(
        title: str,
        reminder_type: str = "custom",
        enabled: bool = True,
        trigger_minutes: int | None = None,
        repeat_type: str | None = None,
        repeat_days: str | None = None,
        one_time_at: str | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
        action_message: str | None = None,
) -> dict[str, Any]:
    title = _clean_optional_str(title, 80)
    if not title:
        return {"error": "invalid_argument", "message": "提醒标题不能为空"}
    if reminder_type not in {"sitting", "drink", "rest", "custom"}:
        reminder_type = "custom"
    return {
        "title": title,
        "reminderType": reminder_type,
        "enabled": bool(enabled),
        "triggerMinutes": _clamp_int(trigger_minutes, 30, 1, 1440) if trigger_minutes is not None else None,
        "repeatType": _clean_optional_str(repeat_type, 20),
        "repeatDays": _clean_optional_str(repeat_days, 40),
        "oneTimeAt": _clean_optional_str(one_time_at, 30),
        "startTime": _clean_optional_str(start_time, 10),
        "endTime": _clean_optional_str(end_time, 10),
        "actionVibrate": True,
        "actionBuzzer": False,
        "actionOled": True,
        "actionMessage": _clean_optional_str(action_message, 120),
    }


def create_reminder_rule(
        config: RunnableConfig,
        title: str,
        reminder_type: str = "custom",
        enabled: bool = True,
        trigger_minutes: int | None = None,
        repeat_type: str | None = None,
        repeat_days: str | None = None,
        one_time_at: str | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
        action_message: str | None = None,
) -> str:
    """创建提醒规则。允许 sitting、drink、rest、custom；不允许删除规则或执行设备控制命令。一次性提醒使用 repeat_type="once" 和 one_time_at="yyyy-MM-dd HH:mm:ss"。"""
    body = _build_reminder_rule_body(
        title, reminder_type, enabled, trigger_minutes, repeat_type, repeat_days, one_time_at,
        start_time, end_time, action_message,
    )
    if "error" in body:
        return json.dumps(body, ensure_ascii=False, default=_json_default)
    auth, tenant_id = _get_user_config(config)
    data = _request_yudao("POST", "/iot/terminal/reminder/create", auth, tenant_id, body=body)
    return json.dumps(data, ensure_ascii=False, default=_json_default)


def update_reminder_rule(
        config: RunnableConfig,
        id: int,
        title: str,
        reminder_type: str = "custom",
        enabled: bool = True,
        trigger_minutes: int | None = None,
        repeat_type: str | None = None,
        repeat_days: str | None = None,
        one_time_at: str | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
        action_message: str | None = None,
) -> str:
    """更新提醒规则基础信息。必须提供规则 id；不允许删除规则或执行设备控制命令。"""
    body = _build_reminder_rule_body(
        title, reminder_type, enabled, trigger_minutes, repeat_type, repeat_days, one_time_at,
        start_time, end_time, action_message,
    )
    if "error" in body:
        return json.dumps(body, ensure_ascii=False, default=_json_default)
    body["id"] = _clamp_int(id, 0, 1, 9_999_999_999)
    auth, tenant_id = _get_user_config(config)
    data = _request_yudao("PUT", "/iot/terminal/reminder/update", auth, tenant_id, body=body)
    return json.dumps(data, ensure_ascii=False, default=_json_default)


def toggle_reminder_rule(config: RunnableConfig, id: int, enabled: bool) -> str:
    """启用或禁用一条提醒规则。不会删除规则。"""
    auth, tenant_id = _get_user_config(config)
    data = _request_yudao("PUT", "/iot/terminal/reminder/toggle",
                          auth, tenant_id,
                          body={"id": _clamp_int(id, 0, 1, 9_999_999_999), "enabled": bool(enabled)})
    return json.dumps(data, ensure_ascii=False, default=_json_default)


def update_reminder_rule_status(config: RunnableConfig, id: int, status: str) -> str:
    """修改一条提醒规则状态。status 只能是 pending、completed、overdue。"""
    status = _clean_optional_str(status, 20) or "pending"
    if status not in {"pending", "completed", "overdue"}:
        return json.dumps({"error": "invalid_argument", "message": "状态只能是 pending、completed、overdue"},
                          ensure_ascii=False)
    auth, tenant_id = _get_user_config(config)
    data = _request_yudao("PUT", "/iot/terminal/reminder/status",
                          auth, tenant_id,
                          body={"id": _clamp_int(id, 0, 1, 9_999_999_999), "status": status})
    return json.dumps(data, ensure_ascii=False, default=_json_default)


def acknowledge_reminder_log(config: RunnableConfig, id: int) -> str:
    """确认一条提醒日志，将日志状态标记为已确认。不会删除日志。"""
    auth, tenant_id = _get_user_config(config)
    data = _request_yudao("PUT", "/iot/terminal/reminder/log/acknowledge",
                          auth, tenant_id,
                          body={"id": _clamp_int(id, 0, 1, 9_999_999_999)})
    return json.dumps(data, ensure_ascii=False, default=_json_default)


def create_forward_rule(config: RunnableConfig, rule_name: str, source_app: str | None = None,
                        keyword: str | None = None,
                        enabled: bool = True) -> str:
    """创建通知转发规则。只配置转发匹配和提示动作；不允许删除规则。"""
    rule_name = _clean_optional_str(rule_name, 80)
    if not rule_name:
        return json.dumps({"error": "invalid_argument", "message": "转发规则名称不能为空"}, ensure_ascii=False)
    body = {
        "ruleName": rule_name,
        "sourceApp": _clean_optional_str(source_app, 80),
        "keyword": _clean_optional_str(keyword, 120),
        "enabled": bool(enabled),
        "actionVibrate": True,
        "actionBuzzer": False,
        "actionOled": True,
    }
    auth, tenant_id = _get_user_config(config)
    data = _request_yudao("POST", "/iot/terminal/forward/rule/create", auth, tenant_id, body=body)
    return json.dumps(data, ensure_ascii=False, default=_json_default)


def update_forward_rule(config: RunnableConfig, id: int, rule_name: str, source_app: str | None = None,
                        keyword: str | None = None,
                        enabled: bool = True) -> str:
    """更新通知转发规则基础信息。必须提供规则 id；不允许删除规则。"""
    rule_name = _clean_optional_str(rule_name, 80)
    if not rule_name:
        return json.dumps({"error": "invalid_argument", "message": "转发规则名称不能为空"}, ensure_ascii=False)
    body = {
        "id": _clamp_int(id, 0, 1, 9_999_999_999),
        "ruleName": rule_name,
        "sourceApp": _clean_optional_str(source_app, 80),
        "keyword": _clean_optional_str(keyword, 120),
        "enabled": bool(enabled),
        "actionVibrate": True,
        "actionBuzzer": False,
        "actionOled": True,
    }
    auth, tenant_id = _get_user_config(config)
    data = _request_yudao("PUT", "/iot/terminal/forward/rule/update", auth, tenant_id, body=body)
    return json.dumps(data, ensure_ascii=False, default=_json_default)


def toggle_forward_rule(config: RunnableConfig, id: int, enabled: bool) -> str:
    """启用或禁用一条通知转发规则。不会删除规则。"""
    auth, tenant_id = _get_user_config(config)
    data = _request_yudao("PUT", "/iot/terminal/forward/rule/toggle",
                          auth, tenant_id,
                          body={"id": _clamp_int(id, 0, 1, 9_999_999_999), "enabled": bool(enabled)})
    return json.dumps(data, ensure_ascii=False, default=_json_default)


SYSTEM_PROMPT = """你是一个桌面 IoT 终端数据分析助手。

你只能通过工具获取或操作真实业务数据，不能编造设备状态、传感器数值、统计结果、提醒规则、转发规则或备忘录。

能力范围：
- 查询我的个人资料；
- 查询我的设备信息；
- 查询最新温湿度、光照、人体检测、久坐数据和分页传感器记录；
- 查询 1h、6h、24h、7d 的传感器历史数据并分析趋势；
- 查询统计摘要和最近 N 天每日统计；
- 查询提醒规则和提醒日志，并可创建、更新、启用、禁用提醒规则，修改规则状态，确认提醒日志；
- 查询通知转发规则，并可创建、更新、启用、禁用转发规则；
- 查询备忘录，并可创建文本备忘录；
- 联网搜索公开网页信息，用于新闻、时事、最新资料等本系统外的信息。

禁止范围：
- 不允许修改密码、重置密码、修改手机号、解绑设备、删除数据；
- 不允许绑定设备、发送设备控制命令、上报设备心跳或传感器数据；
- 不允许上传文件或语音备忘录；
- 不允许执行任意 SQL 或访问未提供工具覆盖的接口。

回答要求：
- 使用中文；
- 直接输出 Markdown 文本，不要输出 JSON，不要输出代码块包裹；
- 使用清晰 Markdown 排版：标题独占一行，列表每项独占一行，表格使用标准 Markdown 表格；
- 先给结论，再给关键数据依据；
- 对创建、更新、启用、禁用、确认类请求，先复述将要执行的对象和关键参数，再调用工具；
- 创建一次性提醒时，若用户说“X分钟后 / X小时后 / 今天 / 明天 / 今晚”等相对时间，必须根据系统消息提供的当前时间换算成 one_time_at，格式为 yyyy-MM-dd HH:mm:ss，不要反问当前时间；
- 创建提醒规则时，如果用户没有指定提醒类型，使用 reminder_type="custom"；如果是一次性提醒，使用 repeat_type="once"；
- 用户询问新闻、时事、今天、最新、实时、联网信息时，必须先调用联网搜索工具，并在回答中给出来源链接；
- 如果工具返回空数据，明确说明暂无数据；
- 如果工具返回 missing_authorization，提示需要从前端或 Spring Boot 转发登录 token；
- 如果工具返回 http_error 或 network_error，说明接口暂不可用或后端未实现，不要假装成功；
- 如果联网搜索工具返回 missing_tavily_api_key、missing_dependency 或 search_error，明确说明当前联网搜索不可用；
"""


def _build_chat_model():
    if not AI_MODEL:
        raise RuntimeError("未设置 AI_MODEL。")
    if AI_MODEL_PROVIDER == "openai" and not AI_API_KEY:
        raise RuntimeError("未设置模型 API Key。请设置 AI_API_KEY 或 DEEPSEEK_API_KEY。")

    kwargs: dict[str, Any] = {
        "model": AI_MODEL,
        "model_provider": AI_MODEL_PROVIDER,
        "temperature": 0,
    }
    if AI_API_KEY:
        kwargs["api_key"] = AI_API_KEY
    if AI_BASE_URL:
        kwargs["base_url"] = AI_BASE_URL
    return init_chat_model(**kwargs)


def _pick_number(row: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    for key in keys:
        value = row.get(key)
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            try:
                return float(value)
            except ValueError:
                pass
    return None


def _summarize_sensor_history(data: Any, range_value: str) -> dict[str, Any]:
    if isinstance(data, dict) and "error" in data:
        return data
    rows = data
    if isinstance(data, dict):
        for key in ("list", "records", "rows", "data"):
            if isinstance(data.get(key), list):
                rows = data.get(key)
                break
    if not isinstance(rows, list):
        return {"range": range_value, "raw": data}

    temps: list[float] = []
    hums: list[float] = []
    lights: list[float] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        temp = _pick_number(row, ("temperature", "temp", "temperatureValue"))
        hum = _pick_number(row, ("humidity", "hum", "humidityValue"))
        light = _pick_number(row, ("light", "illumination", "lightValue", "lux"))
        if temp is not None:
            temps.append(temp)
        if hum is not None:
            hums.append(hum)
        if light is not None:
            lights.append(light)

    def stats(values: list[float]) -> dict[str, float] | None:
        if not values:
            return None
        return {
            "min": round(min(values), 2),
            "max": round(max(values), 2),
            "avg": round(mean(values), 2),
            "first": round(values[0], 2),
            "last": round(values[-1], 2),
            "delta": round(values[-1] - values[0], 2),
        }

    return {
        "range": range_value,
        "count": len(rows),
        "temperature": stats(temps),
        "humidity": stats(hums),
        "light": stats(lights),
        "firstRows": rows[:3],
        "lastRows": rows[-3:] if len(rows) > 3 else [],
        "note": "历史明细已在 Python 端压缩，避免免费模型 prompt 超限。",
    }


def _build_agent():
    # 允许ai使用的tool
    return create_deep_agent(
        model=_build_chat_model(),
        tools=[
            search_web,
            get_my_profile,
            get_my_device,
            get_latest_sensor_data,
            get_sensor_history,
            get_sensor_page,
            get_stat_summary,
            get_daily_stats,
            get_reminder_rules,
            get_reminder_logs,
            get_forward_rules,
            get_memo_page,
            create_text_memo,
            create_reminder_rule,
            update_reminder_rule,
            toggle_reminder_rule,
            update_reminder_rule_status,
            acknowledge_reminder_log,
            create_forward_rule,
            update_forward_rule,
            toggle_forward_rule,
        ],
        system_prompt=SYSTEM_PROMPT,
    )


def _build_workflow_agent():
    """构建用于工作流/简单聊天的 agent，包含所有业务工具"""
    return create_deep_agent(
        model=_build_chat_model(),
        tools=[
            # 基础工具
            get_current_time,
            search_web,
            # IoT 业务工具
            get_my_profile,
            get_my_device,
            get_latest_sensor_data,
            get_sensor_history,
            get_sensor_page,
            get_stat_summary,
            get_daily_stats,
            get_reminder_rules,
            get_reminder_logs,
            get_forward_rules,
            get_memo_page,
            create_text_memo,
            create_reminder_rule,
            update_reminder_rule,
            toggle_reminder_rule,
            update_reminder_rule_status,
            acknowledge_reminder_log,
            create_forward_rule,
            update_forward_rule,
            toggle_forward_rule,
        ],
        system_prompt=WORKFLOW_SYSTEM_PROMPT,
    )


def _message_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            else:
                parts.append(str(item))
        return "\n".join(part for part in parts if part)
    return str(content)


def _iter_text_tokens(result_stream: Any) -> Iterable[str]:
    try:
        for message in result_stream.messages:
            for token in message.text:
                if token:
                    yield str(token)
    except AttributeError:
        # Fallback for older streaming APIs: emit the final state once.
        output = getattr(result_stream, "output", None)
        if output and output.get("messages"):
            yield _message_content_to_text(output["messages"][-1].content)


def _build_messages(req: ChatRequest) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    messages.append({
        "role": "system",
        "content": (
            "当前系统时间："
            f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}。"
            "处理相对时间请求时必须基于此时间计算。"
        ),
    })
    for item in req.history[-12:]:
        if item.role in {"user", "assistant", "system"} and item.content.strip():
            messages.append({"role": item.role, "content": item.content})
    messages.append({"role": "user", "content": req.message})
    return messages


SIMPLE_CHAT_SYSTEM_PROMPT = """
输出要求：
- 只能输出一个合法 JSON 对象；
- 不要输出 Markdown；
- 不要使用 ``` 代码块；
- 不要解释；
- 所有字段值都必须是字符串。
""".strip()


WORKFLOW_SYSTEM_PROMPT = """
你是一个 IoT 工作流助手。

你可以使用工具获取数据，但最终输出必须是严格合法的 JSON 对象：
- 不要输出 Markdown
- 不要使用 ``` 代码块
- 不要添加任何解释文字
- 只输出 JSON 对象本身

你拥有的工具：
- get_current_time: 获取当前时间
- search_web: 联网搜索
- get_my_profile: 查询个人资料
- get_my_device: 查询设备信息
- get_latest_sensor_data: 查询最新传感器数据
- get_sensor_history: 查询传感器历史数据(1h/6h/24h/7d)
- get_sensor_page: 分页查询传感器记录
- get_stat_summary: 查询统计摘要
- get_daily_stats: 查询每日统计
- get_reminder_rules: 查询提醒规则
- get_reminder_logs: 查询提醒日志
- get_forward_rules: 查询转发规则
- get_memo_page: 查询备忘录
- create_text_memo: 创建文本备忘录
- create_reminder_rule: 创建提醒规则
- update_reminder_rule: 更新提醒规则
- toggle_reminder_rule: 启用/禁用提醒规则
- update_reminder_rule_status: 修改提醒规则状态
- acknowledge_reminder_log: 确认提醒日志
- create_forward_rule: 创建转发规则
- update_forward_rule: 更新转发规则
- toggle_forward_rule: 启用/禁用转发规则

工作流程：
1. 首先检查用户消息中是否包含 JSON 格式要求
2. 如果需要数据，使用相应工具获取
3. 根据用户指定的格式，将工具结果组织成 JSON
4. 输出最终的 JSON 对象

注意：如果用户提供了认证信息，工具可以访问业务数据；否则只能使用基础工具（时间、联网搜索）。
""".strip()


@app.get("/")
async def root():
    return {
        "message": "IoT AI Agent is running",
        "yudaoBaseUrl": YUDAO_BASE_URL,
        "agent": "langgraph",
        "modelProvider": AI_MODEL_PROVIDER,
        "model": AI_MODEL,
        "baseUrl": AI_BASE_URL,
    }


class SimpleChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    conversationId: str | None = None

class SimpleChatResponse(BaseModel):
    content: str

# 工作流专用简单ai模块
@app.post("/simple_chat", response_model=SimpleChatResponse)
async def simple_chat(
        req: SimpleChatRequest,
        x_user_authorization: str | None = Header(default=None, alias="X-User-Authorization"),
        x_internal_secret: str | None = Header(default=None, alias="X-Internal-Secret"),
        tenant_id: str | None = Header(default=None, alias="tenant-id"),
):
    logging.info("用户提问: %s", req.message)

    _check_internal_secret(x_internal_secret)

    # 构建消息，包含当前时间
    messages = [
        {
            "role": "system",
            "content": f"当前系统时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}。\n{WORKFLOW_SYSTEM_PROMPT}"
        },
        {"role": "user", "content": req.message},
    ]

    # 使用 workflow agent 处理
    agent = _build_workflow_agent()
    result = agent.invoke(
        {"messages": messages},
        config={
            "configurable": {
                "thread_id": req.conversationId or str(uuid4()),
                "auth": x_user_authorization,
                "tenant_id": tenant_id,
            }
        },
    )
    content = _message_content_to_text(result["messages"][-1].content)

    logging.info("agent回答: %s", content)

    return SimpleChatResponse(content=content)


@app.post("/chat", response_model=ChatResponse)
async def chat(
        req: ChatRequest,
        x_user_authorization: str | None = Header(default=None, alias="X-User-Authorization"),
        x_internal_secret: str | None = Header(default=None, alias="X-Internal-Secret"),
        tenant_id: str | None = Header(default=None, alias="tenant-id"),
):
    _check_internal_secret(x_internal_secret)
    conversation_id = req.conversationId or str(uuid4())
    agent = _build_agent()
    result = agent.invoke(
        {"messages": _build_messages(req)},
        # 不想让ai知道的，比如auth认证信息，ai传json给LangGraph时，tools除了json入参，还可以使用以下Agent Config 注入
        config={
            "configurable": {
                "thread_id": conversation_id,
                "auth": x_user_authorization,
                "tenant_id": tenant_id,
            }
        },
    )
    content = _message_content_to_text(result["messages"][-1].content)

    return ChatResponse(conversationId=conversation_id, content=content)


@app.post("/chat/stream")
async def chat_stream(
        req: ChatRequest,
        x_user_authorization: str | None = Header(default=None, alias="X-User-Authorization"),
        x_internal_secret: str | None = Header(default=None, alias="X-Internal-Secret"),
        tenant_id: str | None = Header(default=None, alias="tenant-id"),
):
    _check_internal_secret(x_internal_secret)
    conversation_id = req.conversationId or str(uuid4())

    def generate():
        full_content: list[str] = []
        try:
            yield _sse("meta", {"conversationId": conversation_id})
            agent = _build_agent()
            stream = agent.stream_events(
                {"messages": _build_messages(req)},
                config={
                    "configurable": {
                        "thread_id": conversation_id,
                        "auth": x_user_authorization,
                        "tenant_id": tenant_id,
                    }
                },
                version="v3",
            )

            for token in _iter_text_tokens(stream):
                full_content.append(token)
                yield _sse("token", token)

            if not full_content:
                output = getattr(stream, "output", None)
                if output and output.get("messages"):
                    content = _message_content_to_text(output["messages"][-1].content)
                    full_content.append(content)
                    yield _sse("token", content)
            yield _sse("done", {"conversationId": conversation_id, "content": "".join(full_content)})
        except Exception as exc:
            yield _sse("error", {"message": str(exc)})

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/agent")
async def agent_query(
        question: str,
        authorization: str | None = Header(default=None),
        x_internal_secret: str | None = Header(default=None, alias="X-Internal-Secret"),
        tenant_id: str | None = Header(default=None, alias="tenant-id"),
):
    _check_internal_secret(x_internal_secret)
    req = ChatRequest(message=question)
    return await chat(req, x_user_authorization=authorization, x_internal_secret=x_internal_secret, tenant_id=tenant_id)


@app.get("/agent/{question}")
async def agent_path(
        question: str,
        authorization: str | None = Header(default=None),
        x_internal_secret: str | None = Header(default=None, alias="X-Internal-Secret"),
        tenant_id: str | None = Header(default=None, alias="tenant-id"),
):
    _check_internal_secret(x_internal_secret)
    req = ChatRequest(message=question)
    return await chat(req, x_user_authorization=authorization, x_internal_secret=x_internal_secret, tenant_id=tenant_id)


# 配置日志输出到控制台
logging.basicConfig(
    level=logging.INFO,  # 设置最低日志级别为 INFO
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)


if __name__ == "__main__":
    import asyncio
    import uvicorn

    server_config = uvicorn.Config(
        "main:app",
        host=os.getenv("AI_HOST", "0.0.0.0"),
        port=int(os.getenv("AI_PORT", "8000")),
        log_level=os.getenv("AI_LOG_LEVEL", "info"),
    )
    try:
        asyncio.run(uvicorn.Server(server_config).serve())
    except KeyboardInterrupt:
        pass
