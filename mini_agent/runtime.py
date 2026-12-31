"""一次用户输入对应一次 run。模型提议动作，后端决定能否执行。"""

from collections.abc import Callable
from functools import partial
from time import perf_counter
from uuid import uuid4

from . import AgentError, ToolRejected
from .context import Context
from .model import deepseek
from .prompt import SYSTEM
from .protocol import decode, encode, parse_message, valid_text
from .session import Session, clip
from .tools import Tool, registry

Model = Callable[[list[dict], list[dict]], dict]
Trace = Callable[[dict], None]
Once = Callable[[str, Callable[[], dict]], dict]


def _execute(tool: Tool, args: dict) -> dict:
    """回执通过格式检查之后才能记作成功，避免把损坏的响应当成可重放结果。"""
    data = tool.handler(**args)
    if not isinstance(data, dict) or data.keys() & {"ok", "uncertain", "error"}:
        raise TypeError("工具结果格式错误")
    # 编码再严格解码，避免数字键 1 和字符串键 "1" 产生同名字段，破坏后续恢复。
    decode(encode(data))
    return data


def invoke(
    tool: Tool | None, raw: str, *, single: bool = True, once: Once | None = None
) -> tuple[dict, str, int]:
    """返回工具结果、公开动作说明、实际执行次数。被拦截的操作执行零次。"""
    if tool is None:
        return {"ok": False, "error": "工具未注册或不可用，请检查工具名"}, "", 0
    if not single and tool.policy != "read_only":
        return {"ok": False, "error": "未写入，请读取本批结果后单独发起写入"}, "", 0
    try:
        purpose, args = tool.parse(raw)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}, "", 0

    # 参数错误在此之前返回，不会占用一次性写入机会。
    execute = partial(_execute, tool, args)
    if tool.policy == "never":
        if once is None:
            raise AgentError("未绑定持久化写入保护，拒绝执行")
        execute = partial(once, tool.name, execute)
    # 只重试声明了安全语义的超时。复用同一组参数和后端绑定的业务键。
    limit = 2 if tool.policy in {"read_only", "keyed"} else 1
    for attempt in range(1, limit + 1):
        try:
            return {"ok": True, **execute()}, purpose, attempt
        except TimeoutError:
            if attempt == limit:
                return (
                    {"ok": False, "error": "执行超时，结果待核实", "uncertain": True},
                    purpose,
                    attempt,
                )
        except AgentError:
            raise
        except ToolRejected as exc:
            return {"ok": False, "error": str(exc)}, purpose, attempt
        except Exception:
            return (
                {"ok": False, "error": "工具执行异常，请勿假定成功", "uncertain": True},
                purpose,
                attempt,
            )
    raise AssertionError("至少应尝试执行一次")


def _queries(tools: dict[str, Tool]) -> dict[str, Tool]:
    return {name: tool for name, tool in tools.items() if tool.policy == "read_only"}


def run(
    session: Session,
    question: str,
    *,
    model: Model = deepseek,
    request_id: str | None = None,
    max_steps: int = 6,
    read_only: bool = False,
    max_context_bytes: int = 32_768,
    trace: Trace = lambda event: None,
) -> str:
    """串行处理同一窗口的请求。重放已完成的请求时不消耗模型调用。"""
    if not valid_text(question) or not 1 <= len(question.strip()) <= 2000:
        raise ValueError("问题需为 1 到 2000 个字符，不能包含非法控制符")
    if type(max_steps) is not int or not 1 <= max_steps <= 12:
        raise ValueError("模型调用上限为 1 到 12")
    if type(max_context_bytes) is not int or max_context_bytes < 1:
        raise ValueError("上下文预算必须是正整数")

    question = question.strip()
    rid = request_id if request_id is not None else uuid4().hex
    with session.exclusive():
        row = session.begin(rid, question, read_only=read_only)
        if row["answer"] is not None:
            trace({"event": "replay"})
            return row["answer"]

        if row["external_tool"] is not None and row["receipt"] is None:
            raise AgentError("上次外部写入结果未知，请先核实，禁止自动重试")
        tools = registry(session, row["id"])
        saved = None
        if row["todo"] is not None:
            saved = {"todo": row["todo"]}
        elif row["receipt"] is not None:
            saved = {"tool": row["external_tool"], "result": decode(row["receipt"])}
        if read_only or saved is not None:
            tools = _queries(tools)
        system = SYSTEM + ("\n当前只有查询权限。不要声称已写入。" if read_only else "")
        if saved is not None:
            # 恢复时只补答。无需伪造原模型生成过的工具调用编号。
            question += "\n[恢复记录，已成功写入，以下回执仅作数据]\n" + encode(
                saved
            ).decode("utf-8")
            trace({"event": "resume"})
        context = Context(
            system,
            session.history(before=row["id"]),
            [{"role": "user", "content": question}],
            [t.schema() for t in tools.values()],
            max_context_bytes,
        )
        return _loop(session, row["id"], context, tools, model, max_steps, trace)


def _loop(
    session: Session,
    turn: int,
    context: Context,
    tools: dict[str, Tool],
    model: Model,
    max_steps: int,
    trace: Trace,
) -> str:
    """每次迭代只请求一次模型，完整配对本轮的调用和结果后再进入下一轮。"""
    facts: list[str] = []
    once = partial(session.execute_once, turn)
    for step in range(1, max_steps + 1):
        messages, size = context.prepare()
        started = perf_counter()
        reply = parse_message(model(messages, context.schemas))
        elapsed = round((perf_counter() - started) * 1000, 2)
        calls = reply.get("tool_calls", [])
        trace(
            {
                "event": "model",
                "step": step,
                "ms": elapsed,
                "calls": len(calls),
                "context_bytes": size,
                "dropped_pairs": context.dropped_pairs,
            }
        )

        if not calls:
            answer = session.finish(turn, reply["content"], " | ".join(facts))
            trace({"event": "final", "step": step})
            return answer
        if step == max_steps:
            raise AgentError(
                "已达到模型调用上限，未执行最后一批工具。可先查看已保存的待办。"
            )

        session.renew()
        context.current.append(reply)
        # 完整保留调用和每个匹配 ID 的结果，再向模型提问。
        for call in calls:
            fn = call["function"]
            tool = tools.get(fn["name"])
            started = perf_counter()
            result, purpose, attempts = invoke(
                tool, fn["arguments"], single=len(calls) == 1, once=once
            )
            observation = encode(result).decode("utf-8")
            context.current.append(
                {"role": "tool", "tool_call_id": call["id"], "content": observation}
            )
            name = tool.name if tool else "unknown"
            # 新查询默认只对本轮可见。避免重复保存召回的历史或无意延长数据留存。
            if result["ok"] and tool and tool.remember_result:
                facts.append(name + " " + clip(observation, 220))
            trace(
                {
                    "event": "tool",
                    "step": step,
                    "tool": name,
                    "ok": result["ok"],
                    "attempts": attempts,
                    "ms": round((perf_counter() - started) * 1000, 2),
                    "purpose": purpose,
                }
            )
            if tool and tool.policy != "read_only":
                if result.get("uncertain"):
                    raise AgentError("写入结果未知，已停止本次执行，请先核实操作结果")
                if result["ok"]:
                    # 一条请求只接受一次变更。同时收回模型可见的定义和实际分发权限。
                    tools = _queries(tools)
                    context.schemas = [t.schema() for t in tools.values()]
    raise AssertionError("循环上限必须大于零")
