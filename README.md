# Mini Agent

[![CI](https://github.com/QiQiyzhu/mini-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/QiQiyzhu/mini-agent/actions/workflows/ci.yml)

一个用 Python 标准库手写的命令行 Agent。模型决定直接回答或调用工具，运行时负责校验、执行、回传和停止。SQLite 按用户和窗口保存对话与待办。

[主循环](mini_agent/runtime.py#L133) · [工具注册](mini_agent/tools.py#L138) · [记忆与隔离](mini_agent/session.py) · [AI 辅助记录和实测](docs/AI_NOTES.md) · [架构题 4 · 重试与幂等](docs/IDEMPOTENCY.md) · [协作与扩展](CONTRIBUTING.md)

## 先跑一遍

在仓库根目录使用 Python 3.11 及以上版本。离线演示和测试都不需要账号、密钥或第三方依赖。

```console
python -m mini_agent --demo
python -m mini_agent --demo recovery --trace
python -m unittest discover -s tests -v
```

`--demo` 用[固定的模型回复](mini_agent/demo.py)展示协议。计算、SQLite 内存库写入和重复请求检查都会真实执行。预期输出如下。

```text
用户 > 请计算 17×23，把结果记成待办。
第 1 步 > calculator · 计算数量
第 2 步 > todo_add · 记录结果
第 3 步 > 返回答案
助手 > 已写入待办：核对数量 391
同一请求再次提交，待办列表 > ['核对数量 391']
```

### 同一个人开两个窗口

在仓库根目录运行下方的[示例和测试](tests/test_session.py)。窗口 1 查询广州模拟天气，写入带伞提醒。窗口 2 根据“本周完成搜索联调，下周做压测”生成一段周报，查制度并写入提交提醒。复用同一组请求编号，每次重新打开数据库。分别做一次普通追问，再用 `todo_list` 查待办。

[离线示例](examples/windows.py)中模型的动作和周报文字均预先设定，最后两行来自真实工具结果。测试还检查模型实际收到的历史，确认窗口 1 没有压测计划，窗口 2 没有天气或带伞提醒。

```console
python -m examples.windows
python -m unittest -v tests.test_session.SessionTests.test_two_populated_windows_and_tool_follow_up
```

### 如果进程恰在保存后退出

第二条演示命令会先显示一条未完成请求，随后输出 `resume` 和 `replay`，待办列表中只有一条“核对数量 391”。`--trace` 将结构化轨迹单独写到标准错误。

`python -m unittest -v tests.test_recovery` 在临时库里复现这类故障。其中一项让子进程写入 391 后直接退出，父进程先确认租约尚未过期，然后推进测试时钟再接管。第一次恢复用一次模型调用补回最终答复，第二次重放用零次，最后只有一条待办。其他用例验证只读权限、旧库迁移与历史边界。

## 为什么用显式循环和 SQLite

这个 CLI 需要把工具结果交还给模型，让它决定下一步。一个有限的 `for` 循环就能表明每次模型调用消耗了几步、在哪一步写入、何时必须停止。工具注册和模型适配器可以分别替换。交互、离线演示和恢复复用同一个 `run`。

本地进程重启后仍需知道哪些待办写成功了。把请求行、权限和写入结果放在一个 SQLite 文件里，可以在一笔事务中检查和更新。代价是写事务要排队，使用场景限于可信单机。模型推理和外部工具等待均放在事务之外。

## 一条消息怎样完成

```mermaid
sequenceDiagram
    participant U as 用户
    participant R as Python 运行时
    participant M as 模型
    participant T as 工具
    participant D as SQLite
    U->>R: 计算并记录
    R->>D: 取得窗口使用权，查请求和历史
    R->>M: 规则、历史、问题、工具定义
    M-->>R: 调用 a，calculator
    R->>T: 校验并计算 17 × 23
    T-->>R: 391
    R->>M: 回填 a 的结果
    M-->>R: 调用 b，todo_add
    R->>D: 按本次请求的行号写入待办
    D-->>R: created = true
    R->>M: 回填 b 的结果
    M-->>R: 最终回答
    R->>D: 保存答案并释放窗口
    R-->>U: 已写入待办，核对数量 391
```

1. [`run`](mini_agent/runtime.py#L79) 收到一条消息，按用户、窗口、请求编号查重。已完成的请求直接返回旧答复。新请求加载历史，并按权限生成可见的工具列表。
2. [`_loop`](mini_agent/runtime.py#L133) 调用可替换的 `model(messages, tools)`。默认[适配器](mini_agent/model.py)使用 [DeepSeek Tool Calls](https://api-docs.deepseek.com/zh-cn/guides/tool_calls/) 和 `tool_choice=auto`。普通聊天可以直接结束。
3. [`parse_message`](mini_agent/protocol.py#L42) 检查角色、文本、调用 ID 和结构。[`Tool.parse`](mini_agent/tools.py#L88) 用同一份参数规则验证 JSON，拒绝重复键、多余字段和越界值。可选的公开动作说明 `purpose` 会从工具参数中取出，用 `--explain` 展示。用户、窗口和请求行由 Python 绑定。
4. [`invoke`](mini_agent/runtime.py#L31) 按名称查表执行。一批最多 4 个调用，独立查询按顺序完成。写入必须单独发起，混合批次里的写操作会得到失败结果。每个结果通过 `tool_call_id` 回到原调用。参数错误和除零等错误允许模型修正。
5. 模型给出正文后保存并返回。默认每条消息最多请求模型 6 次，最后一次仍提出调用时直接停止，避免执行无法回传的新操作。模型连接失败或协议损坏也会中止。重试与异常恢复见[设计说明](docs/IDEMPOTENCY.md)。

| 工具 | 参数 | 行为 |
| --- | --- | --- |
| `calculator` | `expression` | 用 AST 白名单和 Decimal 执行四则运算、括号和正负号，限制长度、节点数和数值范围 |
| `search` | `query` | 查询三条示例制度，未命中返回空列表 |
| `weather` | `city` | 广州、厦门、北京的固定模拟天气，不提供实时预报 |
| `todo_add` | `text` | 当前请求至多新增一项，重复提交不能覆盖旧内容 |
| `todo_list` | 无 | 本窗口最近 10 条待办及 `has_more` |
| `recall` | `query`、可选整数 `limit` | 按字面关键词检索本窗口已完成问答、待办和工具摘录，默认 2 条，最多 3 条 |

## 记忆的读取时机和位置

| 时机 | 放入模型的位置 | 范围 |
| --- | --- | --- |
| 受理新请求 | 首条 `system` 后、当前 `user` 前的成对历史问答 | [最近 8 轮](mini_agent/session.py#L258)按时间正序排列。最近 3 轮问题和答案各取前 800 字符，较早 5 轮分别取 100 和 120 字符 |
| 形成历史回答 | 对应 `assistant` 正文末尾 | 补入该轮新增待办和计算、制度、天气结果摘录，事实摘录近期最多 360 字符，较早最多 90 字符 |
| 当前问题需要工具 | `assistant(tool_calls)` 后面紧跟同 ID 的 `tool` 消息 | 保留完整调用和结果，不把工具输出升为系统指令 |
| 缺少更早的细节 | 模型选择 `recall` 后作为 `tool` 结果回传 | 只查当前用户和窗口已完成请求的原问题、最终答案、待办和工具摘录。每条最多 240 字符，围绕命中位置截取 |
| 再次发送模型请求前 | [`Context.prepare`](mini_agent/context.py#L18) 检查 `messages` 和 `tools` | 默认合计 32,768 个 UTF-8 字节。超出时逐对移除最旧历史，保留规则和本次调用链。仍过大则中止。字节预算不等于模型 token 数 |

查询工具通过 `remember_result=True` 选择保留摘录。默认只保留最终问答，`recall` 结果不会被再次单独写成工具摘录。历史压缩会丢失细节。`recall` 不做语义匹配，关键词搜索开销随本窗口数据量增长。跨轮需要准确读取已有待办时使用 `todo_list`。

### 断线后的历史边界

假设第 2 条请求问“刚才那个数是多少”，它断线后第 3 条提到了 999。恢复第 2 条时，自动历史与 `recall` 只读编号小于 2 的已完成问答。`todo_list` 还可以看第 2 条自己已写的待办。窗口外和第 3 条的数据都不进入模型。这里按首次受理的行号排序，较早请求后来补完的答复可能可见，没有保存逐时刻快照。交互命令 `/todos` 仍显示当前窗口最新状态。

如果待办或写工具回执已经落库，运行时在本轮用户消息末尾附上 JSON 格式的恢复记录，移除写工具，输出 `resume` 事件。同一轮写入成功后，也会同时撤掉写工具定义和执行权限。持久层仍检查只读标记、请求行和旧值。已结束的请求直接返回原答复，只有 `replay` 事件。

## 怎样观察一次决策

运行 `python -m mini_agent --demo --trace --explain`。当模型提议 `calculator` 时，`function.arguments` 中可以包含 `{"expression":"17*23","purpose":"计算数量"}`。`purpose` 是给用户看的动作说明，框架解析后只把 `expression` 交给工具。模型没有提供说明时，轨迹仍能看到工具名、步骤和执行结果状态。返回正文、工具提议、公开动作说明分别处理，不要求模型披露私有推理。默认轨迹不会写入参数或回答正文。

## 使用真实模型

在自己的环境中设置 `DEEPSEEK_API_KEY`。真实模式会把问题、选中的历史、工具定义与本轮结果发到 DeepSeek，可能产生费用。凭据只用于请求头。请使用虚构数据和独立测试库。

PowerShell 可以在临时窗口中隐藏输入，结束后清除这个临时变量。已经配置好的环境可直接运行 `python -m mini_agent --user alice --session A --trace`。

```powershell
$env:DEEPSEEK_API_KEY = [System.Net.NetworkCredential]::new('', (Read-Host 'DeepSeek API key' -AsSecureString)).Password
try {
    python -m mini_agent --user alice --session A --trace
} finally {
    Remove-Item Env:DEEPSEEK_API_KEY
}
```

交互时可输入以下内容。保持同一数据库和用户，把 `--session A` 换成 `--session B` 可核对隔离，再切回 A 验证持久化。

```text
请算 17×23，再新增一条待办，内容是“核对数量 X”，把 X 换成计算结果。
刚才的数再加 9 是多少？不用记录。
第一次乘法的结果是多少？只复述。
/todos
/quit
```

需要检查重放时，在已配置凭据的环境中把下面的命令运行两次。第二次会输出 `replay`。只有在重试原业务意图时才复用请求编号。

```console
python -m mini_agent --user alice --session A --request-id note-1 --trace -m "新增一条待办，核对发票"
```

如果程序中断时没有记下自动生成的编号，可在同一数据库、用户和窗口离线查询。输出按提交时间从新到旧排列，只含 `request_id`、`read_only`、`todo_saved` 和 `needs_review`。空数组表示没有未完成记录。自定义编号也会显示，别把敏感信息放进编号。

```console
python -m mini_agent --user alice --session A --pending
```

`needs_review=true` 表示没有收到可验证的外部回执。可能仍在执行，也可能已经生效。此时拒绝自动恢复，需要先查下游。内置工具没有外部写入，这条路径用[模拟服务](tests/test_effects.py)验证。

未完成的请求可能仍在运行。先确认原进程已经退出。如果它来不及释放租约，最多需等 90 秒再恢复。将下方的 `note-1` 换成原编号，保持相同的数据库、用户和窗口。

```console
python -m mini_agent --user alice --session A --retry note-1 --trace
```

`--retry` 恢复原问题和原权限，不接受额外的消息或权限参数。已完成时可以离线重放。尚未完成时仍会调用模型，可能产生费用。若上次中断发生在落库前，找不到该编号，需重新提交原问题。打开旧版库会补充权限和外部回执字段，未完成的旧请求缺少原权限记录，按只读处理。建议先备份旧库，避免两个版本同时操作同一文件。

| 参数 | 作用 |
| --- | --- |
| `--db` | SQLite 路径，默认在工作目录创建 `mini-agent.sqlite3` |
| `--pending`、`--retry ID` | 查找未完成的编号，或按原权限恢复指定请求。两者都不在错误路径新建文件 |
| `--max-steps`、`--max-context-bytes` | 分别限制模型调用次数和上下文字节数 |
| `--read-only` | 从工具注册表移除写操作，仍保存对话。只希望起草时可开启 |
| `--trace` | 标准错误输出 JSON 事件，只含步骤、耗时、调用统计、工具名和状态等预选字段 |
| `--explain` | 单独展示模型提供的简短动作说明 `purpose`，可能包含用户内容。私有推理字段会被丢弃 |

## 开发与验证

[协作指南](CONTRIBUTING.md)包含模块地图、可直接运行的工具扩展示例和提交前检查。用 `python -m unittest -v tests.test_cli.CommandLineTests.test_real_adapter_pairs_calls_and_withdraws_writes_after_success` 可在离线条件下逐次核对三个 HTTP 请求体中的消息与工具权限，测试仅替换网络连接。

[离线测试](tests)涵盖模型适配器、协议、工具、混合批次、窗口竞争、过期恢复、历史预算和命令行。可选开发工具可安装到独立虚拟环境中。

```console
python -m pip install ".[dev]"
ruff check mini_agent examples tests
ruff format --check mini_agent examples tests
python -m mypy
python -m coverage run -m unittest discover -s tests
python -m coverage report
```

[CI](.github/workflows/ci.yml) 在 Linux 和 Windows 验证离线运行，另检查格式、类型、分支覆盖率和安装后的命令。真实模型验收是独立选项，需配置自己的凭据并显式执行 `python -m examples.verify_live --live`。详见[验收输入与实测记录](docs/AI_NOTES.md)。

### 适用边界

- 这是可信本地 CLI。用户和窗口标识用于数据隔离，不提供身份认证。SQLite 明文保存历史，未实现自动清理。不要上传凭据、会话库或私人日志。
- 同一窗口用 90 秒可续期租约协调并发。窗口忙时返回可重试错误，其他窗口可以继续对话。没有跨主机调度或外部订单系统。
- 适配器设置 35 秒套接字超时、800 个输出 token 和响应体上限。内置工具在本地同步执行，超时重试依赖工具报告超时，无法强制终止任意阻塞函数。
- 模型可能误解用户意图。涉及外部付款、下单等高风险操作时还需要身份验证、明确确认、下游幂等和对账机制。
