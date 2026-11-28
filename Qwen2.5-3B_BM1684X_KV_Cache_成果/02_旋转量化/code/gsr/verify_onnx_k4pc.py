# -*- coding: utf-8 -*-
"""验证 k4pc ONNX 导出图结构：检查 FWHT 蝴蝶网络与 per-channel K 量化节点是否嵌入"""
import onnx
from collections import Counter

for name, path in [("block", "/workspace/qwen_gsr/onnx_k4pc/block/block.onnx"),
                   ("cache", "/workspace/qwen_gsr/onnx_k4pc/cache/cache.onnx")]:
    m = onnx.load(path)  # 默认加载 external data
    nodes = m.graph.node
    print(f"===== {name}.onnx 节点数={len(nodes)} =====")
    ops = Counter(n.op_type for n in nodes)
    print("节点类型分布:", dict(ops.most_common(20)))

    # 关键检查：量化相关算子
    qops = [n for n in nodes if n.op_type in ("ReduceMax", "ReduceMin", "ReduceMean",
                                              "Round", "Clamp", "Mul", "Div")]
    print(f"量化相关算子数量: {len(qops)}")
    # per-channel 量化特征: ReduceMax(axis=last) + Div(scale) + Round + Clamp + Mul(反量化)
    redmax = [n for n in nodes if n.op_type == "ReduceMax"]
    redmin = [n for n in nodes if n.op_type == "ReduceMin"]
    rnd = [n for n in nodes if n.op_type == "Round"]
    print(f"ReduceMax: {len(redmax)}  ReduceMin: {len(redmin)}  Round: {len(rnd)}")
    if redmax:
        n0 = redmax[0]
        axes = list(n0.attribute[0].ints) if n0.attribute else None
        print(f"  首个 ReduceMax: 名={n0.name} axes={axes} 输入={list(n0.input)}")
    if redmin:
        n0 = redmin[0]
        axes = list(n0.attribute[0].ints) if n0.attribute else None
        print(f"  首个 ReduceMin: 名={n0.name} axes={axes} 输入={list(n0.input)}")
    if rnd:
        n0 = rnd[0]
        print(f"  首个 Round: 名={n0.name} 输入={list(n0.input)} 输出={list(n0.output)}")

    # FWHT 蝴蝶特征: 每层 2^h 尺度下 Add+Sub 成对出现
    adds = [n for n in nodes if n.op_type == "Add"]
    subs = [n for n in nodes if n.op_type == "Sub"]
    print(f"Add: {len(adds)}  Sub: {len(subs)}  (FWHT 蝴蝶网络应含大量成对 Add/Sub)")

    # 输入/输出名检查
    print("图输入:", [i.name for i in m.graph.input][:4], "...")
    print("图输出:", [o.name for o in m.graph.output][:3], "...")
    print()
