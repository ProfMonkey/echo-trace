# 方法 F：组合证据搜索

`echo_trace.methods.compositional.search` 实现有界、离线的组合证据搜索。它处理的不是“哪一条记忆最相似”，而是明确规则下的 AND/OR 证明：一条规则的全部前提均为 AND；能导向同一结论的不同规则或不同绑定则为 OR 路径。

## 调用

```python
from echo_trace.methods.compositional import search

result = search(
    "P1 的办公地点 B1",
    corpus,
    budget=100,
    target={"subject": "P1", "object": "B1", "relation": "office_location"},
    rules=[{
        "id": "workstation_location",
        "premises": [
            {"predicate": "uses", "args": ["?person", "?workstation"]},
            {"predicate": "located_in", "args": ["?workstation", "?building"]},
        ],
        "conclusion": {"predicate": "office_location", "args": ["?person", "?building"]},
    }],
)
```

`target` 必须显式给出；查询文本仅是检索方向，不能被猜测或当作证据。每个返回 ID 都来自输入 `corpus`。

## 算法与成本

1. 扫描记忆并按严格的、文档化的英文模式抽取带源 ID 的事实。
2. 以这些事实为叶节点，有限次应用单调 Horn 规则。每个已尝试的新规则实例消耗一个在线预算单位；同一事实最多保留八种证据集，防止组合爆炸。
3. 用已得到的事实反向呈现目标规则的已满足前提与 `missing` 前提。缺少前提的状态保留在 `unresolved`，不被当作证明。
4. 仅在目标事实由原始事实或规则闭包得到后，执行显式验证并放入 `completed_proofs`。对每个候选集逐项删除一条 ID 后重新从原始事实执行规则闭包；若仍可证明目标即删除该冗余 ID。验证也消耗预算。

`cost.preprocessing_memories_scanned` 是离线扫描，`scored_candidates` 是抽到的事实数，`expansion_steps` 是规则实例次数，`verification_calls` 是已完成目标的验证次数。`budget_used` 是后两项共同受限的在线成本；耗尽时停止并返回当前未完成状态。

## 支持的文本模式与限制

为避免把共现当作关系，抽取器只识别合成基准使用的英文句式：`Person ... uses workstation ...`、`Workstation ... is located in building ...`、项目/凭证联合授权、项目负责人以及项目办公室位置，并识别直接的 `office location` 事实。其他文本不会被猜成事实；这不是通用自然语言理解。空前提规则被忽略，避免无证据地产生结论。

规则必须是单调、确定性的；上述删除最小化仅在该假设下成立。当前实现对每一事实保留有界数量的最短替代证据集，未对非单调逻辑或任意自然语言做推理；复杂规则下的所有极小集不保证穷尽。`seed` 保留为统一接口参数，但算法本身是确定性的。
