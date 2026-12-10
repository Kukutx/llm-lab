# V6 审计问题在 llm-lab 里的处理

V6（ChatGPT 生成的 LLM Lab 0.6.0）有三轮审计，编号 A（第一轮）、B（第二轮）、C（第三轮）。llm-lab 没有在 V6 代码上修补，而是换了架构：推理和模型管理交给 LM Studio，项目只做评估、检索、微调流水线和发布审核。所以有一部分问题随架构消失，一部分用代码和测试关掉，还有一部分没做。

状态说明：**已处理**＝有代码并有测试或实机验证；**不适用**＝对应的组件不存在了；**未做**＝仍然开放。

## P0：发布证据和发布策略

| 编号 | V6 的问题 | llm-lab | 证据 |
| --- | --- | --- | --- |
| C01、B04、B14 | 门禁规则放在实验配置里，运行中可被改；回滚只按旧规则 | 已处理。策略在独立的 `configs/release-policy.toml`，激活和回滚都按当前策略重算 | `test_policy_lives_outside_the_run` |
| C04、A03 | 报告的分数、数据摘要、模型身份没有和原始输出对照 | 已处理。`verify_report` 从原始输出重新评分，核对评估集哈希、逐题顺序、提问内容、模型 id、解码参数、GGUF 哈希 | `test_tampered_score_is_rejected` |
| C02、A02、A04 | 校验后到写指针前、或激活后，模型文件可被替换 | 已处理。审核时对 LM Studio 实际服务的文件算哈希；`active` 每次读取都重新核对；量化产物设为只读 | `test_served_file_swapped_after_eval_is_rejected`、`test_active_pointer_detects_later_swap` |
| C09、A05 | 1 道题 100% 也能发布 | 已处理。最少题数、Wilson 区间、配对 McNemar 检验 | `test_too_few_items_is_rejected` |
| A01、A16 | 多阶段累计退化不受控 | 已处理。不再分两级门禁，最终服务的量化模型直接和同引擎、同量化的基座比；通用能力用守护评估集按区间下界控制 | `test_guard_suite_blocks_regression`；实测见 this-machine.md |
| C06、A09 | 文本评估接受工具调用、未知结束状态 | 已处理。出现工具调用、非正常结束（含截断）一律判错 | `test_tool_call_in_text_eval_counts_as_wrong`、`test_judge_rejects_truncation_tool_calls_and_errors` |
| A07、A08 | JSON 比较中 true 等于 1；重复键静默覆盖 | 已处理。类型严格比较，重复键判错 | `test_scorers` |
| B16 | 插件可以不产生真实产物而走完流程 | 不适用。没有插件式后端；每个阶段的产物在 `status.json` 里记哈希，审核按哈希核对 | — |
| C07、A15、B01、B02 | 父进程崩溃后子进程继续写；初始化失败留下假 running | 已处理。子进程挂在 Job Object（Windows）或 PDEATHSIG（Linux）上，父进程一死就被结束；锁是 OS 文件锁，进程死亡自动释放；`--resume` 按产物哈希跳过已完成阶段，不需要人工"确认无子进程" | `test_child_dies_with_parent`、`test_lock_released_when_holder_dies`；实机中断并恢复过一次 |

## P1

| 编号 | V6 的问题 | llm-lab |
| --- | --- | --- |
| C03、B17 | 两个工作区用同名 Ollama 候选标签 | 已处理。LM Studio 里的模型路径含工作区随机 id：`llmlab-<ws>/<run_id>` |
| C05 | 请求对象只浅冻结 | 已处理。消息在发送前校验并深拷贝（`test_normalize_messages_is_a_deep_copy`、`test_eval_request_cannot_be_mutated_by_caller`） |
| C08、B07 | HTTP 服务无读超时 | 不适用。项目不再自带 HTTP 服务和 WebUI，界面用 LM Studio 自身 |
| A12 | 服务返回的模型名与请求不同仍被接受 | 已处理。不一致记为错误（`test_answer_from_a_different_model_is_an_error`） |
| A13、A14 | 输出 token 预算无上限；子进程无超时 | 部分处理。解码参数有范围校验；训练子进程没有总时限（训练时间本身可能很长），但随父进程结束 |
| A05、A06、B05 | 近重复、分组泄漏、非法消息顺序 | 已处理。按 NFKC + 空白归一化后去重，`group` 不能跨集合，评估集题目不能出现在训练数据里，消息必须以 user→assistant 结尾（`test_dataset_rejects_*`） |
| B03 | 一个损坏的记录阻断所有任务 | 已处理。`runs` 列表里标为 unreadable，不影响其他运行 |
| B09 | plan 不检查资源 | 已处理。`doctor` 检查训练环境、加速器、llama.cpp、LM Studio；实验配置加载时校验键和取值范围 |
| B11、B13 | 健康检查语义、每次对话都多一次生成 | 不适用。健康和身份改为文件哈希核对，不额外生成 |
| B12 | GGUF 只查 4 字节魔数 | 已处理。由 LM Studio 实际加载并通过评估才算有效 |
| 第三轮静态项 1 | 没强制 safetensors | 已处理。加载时 `use_safetensors=True`、`trust_remote_code=False`；下载脚本只拉 safetensors |
| 第三轮静态项 2 | completion mask 只抽查 | 已处理。每条样本检查 prompt 是 full 的前缀、token 边界一致、被监督的 token 解码后包含答案 |
| B06 | 文件权限宽松 | 未做。Windows 上 workspace 在用户目录下，继承用户 ACL；没有单独加密 |
| A10、A11 | 目录链接、workspace 外路径 | 部分处理。基座和数据路径可以在 workspace 外（有意如此），但按内容哈希记录 |

## 没做的

- 可信签名和供应链验证：哈希只说明内容没变，不说明来源可信。
- 多卡、多机、远程任务、多用户。
- DPO、GRPO 等偏好或强化学习训练；AWQ、GPTQ 量化。
- 用模型打分的开放式评估（目前只有确定性评分）。
- NPU 只有评估脚本（`scripts/npu_check.py`），没有接进发布流程；LM Studio 不支持 NPU。
