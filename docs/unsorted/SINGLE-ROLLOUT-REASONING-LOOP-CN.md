# 普通单分支 rollout 的原生 reasoning_loop 早停

普通 mini-swe-agent rollout 现在复用 serving 侧的原生 token 循环检测；不要求
`parallel.enabled=true` 或多个分支，也不要求开启 hidden/logprobs capture。

## 配置

使用现有配置项，不增加第二套参数：

```yaml
parallel:
  enabled: false
  branch_count: 1
  reasoning_loop:
    enabled: true
    include_post_close: true
    min_generated_tokens: 2048
    repeat_count: 8
    max_period_tokens: 8192
    min_repeated_tokens: 1024
    check_interval_tokens: 64
```

`include_post_close: true` 同时检测推理和 `</think>` 后的输出，包含工具参数里的
循环。检测规则保持原有的精确 token 周期规则，不是一般的语义重复检测。
实际中止会受输出调度粒度影响，不保证恰好在阈值 token 处返回。

## 请求、中止与记录

- managed serving 在启用检测时加载已有 vLLM 插件；未启用 capture 时使用现有的
  request-control-only 模式。普通 agent 请求携带 `dycon_request_owner`，每次
  物理 API 调用有独立 `api_attempt_id`。启动探测等无 agent 身份的请求不进入检测。
- 插件使用现有检测器和引擎 abort 接口，在最终响应返回之前写好原生终止回执。
  单分支回执仅含请求身份、token 数、finish reason 和循环命中信息，不重复保存
  prompt/output token ID 数组。OpenHands 原有回执格式保持兼容。
- mini 模型通过已有 `request-terminal` 接口取得结果，在工具解析前检查
  `abort_completed=true`。命中后保留返回响应与 usage，记录 `action_executed=false`，
  以 `exit_status=reasoning_loop`、`limit_reason=native_reasoning_loop` 结束 attempt，
  不执行残缺工具调用，也不进入 FormatError 纠错循环。
- 后续沿用现有 `execution.limits_retry` 和 outcome 计数逻辑；启用重采时进入
  `retry_pending`，否则按既有 terminal 策略处理。正常的 `length` 响应不因长度本身
  被标记为 reasoning_loop。
- 带 replay 标记的请求继续跳过检测；并行分支继续走已有 coordinator/scoring 路径。

## 生效范围与验证

需要新启动的 managed serving 和 rollout worker 才能完整生效。修改代码不会给已加载
旧代码的进程补上检测；本次变更不自动停止或重启 run。外部 serving 需自行部署插件，
本次没有为外部服务增加自动配置。

回归测试位于 `tests/test_single_reasoning_loop.py` 和
`tests/test_reasoning_loop_plugin.py`，覆盖真实 LiteLLM/agent 调用、无 capture 启动、
推理及 post-close 中止、残缺工具响应、重采衔接、replay/关闭检测及正常结束。

将 step430 run 的 7 段原始 81,920-token 响应，按 64 token 一批送入单分支身份的
serving hook，以模拟引擎验证 abort 和原生终止回执（没有重新在线生成）：

| Task | message index | 中止时输出 token 数 | 阶段 |
| --- | ---: | ---: | --- |
| xarray-6721 | 256 | 14,016 | reasoning |
| xarray-6721 | 321 | 2,048 | reasoning |
| xarray-6461 | 108 | 8,448 | reasoning |
| xarray-6461 | 255 | 13,760 | reasoning |
| sphinx-9591 | 268 | 5,312 | reasoning |
| pytest-7432 | 126 | 2,048 | reasoning |
| astropy-13033 | 90 | 2,048 | post_close |

7 段均得到 `abort_completed=true`。具体回放脚本和结果放在
`temp/reasoning-loop-single-rollout/`，没有读取完整模型权重或执行全量 SHA 校验。
客户端/agent/启动相关 30 项测试和原生检测相关 82 项测试通过；启动测试的假 GPU
枚举通过测试插件补齐，原有测试直接运行时的 GPU 枚举失败在旧代码上也可复现。
既有重采测试另外 44 项通过。
