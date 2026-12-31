# 协作与扩展

先在仓库根目录运行 `python -m mini_agent --demo recovery` 和 `python -m unittest discover -s tests`。两条命令均离线执行。格式、类型与覆盖率检查见 [README](README.md)。

## 改动从哪里开始

| 任务 | 首先看 | 需要保持的行为 |
| --- | --- | --- |
| 换模型 | [model.py](mini_agent/model.py) 与 [protocol.py](mini_agent/protocol.py) | 输入 `messages, tools`，返回一条公开的 assistant 消息。调用 ID 必须能和每个工具结果配对 |
| 增加工具 | [tools.py](mini_agent/tools.py) 与 [工具测试](tests/test_tools.py) | 同一组参数声明同时生成 Schema 和后端校验，权限与重试策略由后端指定 |
| 调整循环或停止条件 | [runtime.py](mini_agent/runtime.py) 与 [循环测试](tests/test_runtime.py) | 保留一整批调用和结果，最后一步不能再执行无法回传的新操作 |
| 调整记忆 | [session.py](mini_agent/session.py)、[context.py](mini_agent/context.py) 与 [记忆测试](tests/test_memory.py) | 所有读取带用户和窗口，补答旧请求时排除后来的记录。压缩只删完整历史对 |
| 修改写入与权限 | [幂等设计](docs/IDEMPOTENCY.md) 与 [恢复测试](tests/test_recovery.py) | 兼容旧库，校验原权限和租约，用不同数据库连接重放同一请求 |
| 修改命令行 | [入口](mini_agent/__main__.py) 与 [命令行测试](tests/test_cli.py) | 主要输出走 stdout，轨迹走 stderr。默认轨迹不能出现正文、原始工具参数或认证信息 |

## 添加一个只读工具

下面的代码在仓库根目录可以直接运行。`purpose` 由框架抽取，处理函数只接收业务参数。

```python
from mini_agent.runtime import invoke
from mini_agent.tools import Parameter, Tool, index_tools


def count_chars(text: str) -> dict:
    return {"length": len(text)}


counter = Tool(
    "count_chars",
    "按 Unicode 码点统计文本长度。",
    (Parameter("text", "待统计的单行文字", 80),),
    count_chars,
    policy="read_only",
)
tools = index_tools([counter])
result, purpose, attempts = invoke(
    tools["count_chars"], '{"text":"广州","purpose":"统计长度"}'
)
assert (result, purpose, attempts) == ({"ok": True, "length": 2}, "统计长度", 1)
```

集成时把 `counter` 放入 `registry` 的工具列表。`index_tools` 检查名称和函数签名，不会试运行处理函数。可选业务参数也要在 Python 中提供默认值。新工具的结果默认仅用于当前调用链，查询工具可显式设 `remember_result=True` 保留短摘录。即使不保留摘录，最终答复仍可能引用结果并进入历史。

### 处理结果与错误

- 返回可安全交给模型的 JSON 对象。`ok`、`error`、`uncertain` 由运行时保留。回执里不要包含凭据或内部报错。
- 参数不合法时，框架在调用前返回错误。工具确定变更从未发生时才能抛出 `ToolRejected`，异常文字应适合公开。连接中断或结果未知时不要伪造拒绝。
- 新写工具默认 `never`。通过 `run` 调用时自动绑定持久化保护。只有底层操作已按稳定业务键去重，才考虑 `keyed`。示例代码只演示查询，实际写入还需要权限、恢复和并发测试。

## 提交前核对

1. 用 [tests/messages.py](tests/messages.py) 构造确定的模型返回，先重现问题。回归测试断言输入、输出和实际落库状态，避免只比较回答文案。
2. 对数据库字段改动，保留旧版库迁移测试。对工具变更，覆盖缺参、多参、类型错误、正常返回和失败路径。对写操作，覆盖同编号重试、断线及只读权限。
3. 运行完整离线测试、Ruff、mypy 和覆盖率检查。修改用户可见行为时同步更新 README 和演示。
4. 检查 `git diff --cached`。提交说明写清复现输入、预期状态和剩余限制。会话库、凭据、私人日志与本地配置留在设备上。
