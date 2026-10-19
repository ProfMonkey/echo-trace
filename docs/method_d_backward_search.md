# 方法 D：目标反向搜索 / 缺失前提

模块：`echo_trace.methods.backward_search.search`。

## 算法

调用方以 `target={"subject": ..., "object": ..., "relation": ...}` 和单调 Horn
规则提供目标及可验证的推理方向。模块先把目标与规则结论统一；每条匹配规则产生
premise **假设**，再分别用 BM25 对该 premise 检索候选记忆。候选必须由模块的确定性
事实解析器解析为完全相同的谓词和参数，才成为已验证前提。所有 premise 都验证后，
才生成 `completed_proofs`；BM25 分数、共现和假设本身都不构成证明。

为限制搜索，状态按 `(predicate, args)` 规范化，递归使用 active-state 循环检测、结果
缓存和最大深度 16。规则循环或缺失前提进入 `unresolved`，不会被报告为证明。

## 接口与规则

```python
from echo_trace.methods.backward_search import search

result = search(
    "person P1 building B1 office location",
    corpus,
    target={"subject": "P1", "object": "B1", "relation": "office_location"},
    rules=[{
        "id": "office_from_workstation",
        "premises": [
            {"predicate": "uses", "args": ["?person", "?workstation"]},
            {"predicate": "located_in", "args": ["?workstation", "?building"]},
        ],
        "conclusion": {"predicate": "office_location", "args": ["?person", "?building"]},
    }],
    budget=20,
)
```

`target` 缺失时，模块只会从同时含 `office location`、`P<数字>` 与 `B<数字>` 的合成
查询中确定性地推断 `office_location`；其他情况返回 unresolved 而不猜测。没有可用
规则时只做目标的直接事实检索，并明确标记无法进行反向规则推理。

## 支持的事实模式

仅解析合成英文语料中的完整句子：

- `Person P uses workstation W.` → `uses(P, W)`
- `Workstation W is located in building B.` → `located_in(W, B)`
- `Person P office location is building B.` → `office_location(P, B)`
- `Person P is assigned to project J.`、`holds credential C.`、`leads project J.`
- `Project J has its office in building B.`

这不是通用自然语言理解；不符合这些模式的文本即使 BM25 排名很高，也只会留作未验证
候选，不会被用作事实。

## 成本和预算

`preprocessing_memories_scanned` 是构建 BM25 索引与事实视图扫描的记忆数，不计入在线
预算。在线每次 BM25 查询、每次候选事实验证、每次规则展开各消耗 1 点；达到 `budget`
即停止，并在 `unresolved` 记录终止原因。`scored_candidates` 是 BM25 返回的原始匹配
候选数，`retrieved_ids` 仅含真实输入记忆 ID，按首次检查顺序去重。

## 已知限制

只支持调用方给出的单调规则和上述少量英文模式；不能从自由文本可靠地产生一般规则，
也不处理否定、歧义、非单调推理或多元事实。它从不读取 `truth.json`、gold evidence 或
gold paths；因此是否找全证据仍需由独立评测程序判断。
