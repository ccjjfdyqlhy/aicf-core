# System-1 决策基座

> System 1 不是另一个模型，是**同一种说话方式**：
> 给它一个封闭选项集，它在**一次前向传播**里把答案分布直接写在下一个
> token 的概率上，不生成推理文本。
>
> System 2 让你「读一段话」，System 1 让你「读一个概率」。

本仓库挂载的 JEV-27B-VL 是双系统混合模型：System 2 走常规生成，
System 1 是训练时融合进权重的 typed-decision 头。

---

## 一、它解决什么

离散判断（是/否、选哪个、打几分、要不要检索）用常规生成来做，
代价是「生成一段话 → 解析 → 丢弃大部分内容」，慢且不稳。

System 1 把这件事变成一次前向（实测本机 **0.55~0.7s**），而且给的是
**可阈值化的置信度** —— 于是可以这么用：

```python
if gate.evaluate(text).value and gate.evaluate(text).confident:
    ...   # 高置信度才走这条分支
```

能落地的场景（本仓库已接的）：

| 场景 | 类型 | 落点 |
|---|---|---|
| emotional state (drives tone and speech rate) | choice | application policy layer |
| crisis detection (keyword prefilter, then model check) | yes_no | application policy layer |
| tool routing | choice | `aicf/harness/decisions/use_cases.py` |
| retrieval gate | yes_no | `aicf/harness/decisions/use_cases.py` |

---

## 二、怎么用（llama.cpp 上的正确姿势）

### 两条通道

| 通道 | 什么时候用 | 怎么走 |
|---|---|---|
| **原生 typed-decision**（`POST /v1/systemone`） | llama.cpp **>= 11773** 且权重带 `<arch>.decision.type` 元数据 | 模型自己回答类型化问题，返回答案分布 |
| **logprobs** | 其它一切情况（JEV、普通模型） | 生成一个 token，读该位置的词表分布 |

原生通道更好：模型读自己的选项 token，概率就是决策头训练出来的那个概率，
不用想办法把答案逼到单个 token 上。llama.cpp 正是**读权重里的
`<arch>.decision.type` 元数据**来决定要不要提供这个端点的，所以判定依据是
权重，不是模型名、也不是权重放在哪个目录（见 `aicf/infra/decision/gguf_meta.py`）。

代码会自动选：能用原生通道就用，不能用就退回 logprobs 通道
（`.split/aicf-ui/aicf_ui/system1_api.py`）。

### logprobs 通道

正确做法是**读 logprobs**：

```
POST /v1/chat/completions
  max_tokens: 1
  temperature: 0
  logprobs: true
  top_logprobs: 32
  chat_template_kwargs: {enable_thinking: false}
→ choices[0].logprobs.content[0] 就是该位置的词表分布
```

拿到的是**同一个分布**，不是降级。三个要点：

1. **选项必须能落到单 token**（`Y`/`N`、`A`..`Z`、数字）。拿到子词碎片
   就拼不回概率。所以语义名（工具名、情绪名）要编号成字母，答完再映射回去
   —— `aicf/harness/decisions/use_cases.py:route_tool` 就是这么做的。
2. **token 变体必须归并**。llama.cpp 的 tokenizer 里 `Y`、` Y`、`Yes`、`yes`
   是不同 token，只取完全相等的那个会漏掉概率质量。
3. **关掉思维链**。`enable_thinking: false` —— 思考会污染第一步的分布。

---

## 三、生命周期（和 TTS 一样：闲置自动释放）

决策模型是**重量级本地服务**：JEV 的 Q4_K_M 权重 16.5G，加载后**占满双卡**
（实测 9.9G + 9.9G）。它挂在**外周资源池**里，与 ASR/TTS/VLM 同一套机制：

```
注册（不占显存）
   ↓ 第一次决策
按需拉起 llama-server（约 9~17s 冷启动）
   ↓ 租约期间
保活（不会被槽位压力驱逐：resident=True）
   ↓ 闲置超过 idle_timeout
IdleReaper 停掉进程 → 归还约 20GB 显存
   ↓ 下次请求
重新拉起
```

**阈值**：`DECISION_IDLE_TIMEOUT`（默认 900s）。**总开关**：
`RESOURCE_IDLE_SHUTDOWN`（不设则跟随 `VOICE_IDLE_SHUTDOWN`）。

> ⚠️ 与 VLM/Bonsai（12G）**不能**同时加载 —— 拉起前有显存预检
> （`DECISION_VRAM_REQUIRED_MB`，默认 17G），不够就跳过决策并降级，
> 而不是硬挤把别人的服务 OOM 掉。

---

## 四、代码地图

```
aicf/infra/decision/client.py          传输：logprobs 通道 + 原生 /v1/systemone 通道 + /props 身份校验 + 探针
aicf/infra/decision/gguf_meta.py       GGUF 头读取：判定"这个权重有没有决策头"
aicf/infra/decision/jev.py             JEV 的发现/端口避让/启动配置（ngl 固定 99、mmproj 放 CPU）
aicf/infra/decision/backends.py        两种取客户端的方式：池托管 / 编排器托管
aicf/infra/resources/decision_service.py  作为外周资源托管（ResourceKind.DECISION）
aicf/harness/decisions/core.py         语义：请求/结果/提示词/分布解释/置信度
aicf/harness/decisions/service.py      门面：把传输与语义接起来
aicf/harness/decisions/use_cases.py    用例：情绪、危机、工具路由、检索闸门、分类
aicf-ui 仓的 aicf_ui/system1_api.py        HTTP contract (/v1/decide, /v1/decide/capabilities)
```

---

## 五、验证

```bash
# unit tests: pure logic, no model load
python3 -m pytest tests/test_decisions_core.py \
                 tests/test_decision_use_cases.py \
                 tests/test_decision_resource.py -q
```

a live run loads the full weights and needs both cards. the console repository
owns its end-to-end verification script.

**参考读数**（本机，2×RTX 2080 Ti）：

| 指标 | 实测 |
|---|---|
| 冷启动 | 9~17s（权重进页缓存后约 9s） |
| 单次决策 | 0.55~0.7s |
| 空闲回收后显存 | 从 9.9G+9.9G 回到桌面占用 |
| 决策质量 | 邮件威胁判定 P(是)=0.946（作者原厂实测 0.968，差异来自提示词措辞） |
| 情绪读数 | 「今天真的太累了」→ 疲惫，置信度 0.997 |

---

## 六、已知边界

- **不产文本**。只能给封闭选项 + 概率。需要 JSON/自由文本的活儿
  （比如人格回写的结构化字段）用不了 —— 得先把接口从「要 JSON」
  改成「多字段决策」。
- **概率校准只对融合了决策头的模型成立**。普通模型也能返回 logprobs，
  但那些概率没校准 —— capabilities 只验证「拿得到 logprobs」。
- **选项必须单 token**。多选上限 256（双字母标签）。
- **每问一次是一次前向**。「情绪 + 是否追问 + 是否危机」就是三次前向。
  所以用例适配器都是**单问题**的，组合使用时由调用方决定要不要付这个延迟
  （危机检测用关键词预筛把 99% 的对话挡在门外）。
- **显存很贵**。它与 VLM（Bonsai 12G）不能共存。
