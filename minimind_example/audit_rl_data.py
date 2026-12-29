"""检查 MiniMind 两份 RL 原始文件的字段、重复输入和交集。只读，不生成训练集。"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def fingerprint(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).digest()


def prompt_info(row, agent):
    messages = row["conversations"]
    if not isinstance(messages, list) or len(messages) < 2:
        raise ValueError("缺少历史消息及末尾 assistant 占位")
    if not all(isinstance(m, dict) and isinstance(m.get("content"), str)
               and m.get("role") in ("system", "user", "assistant", "tool") for m in messages):
        raise ValueError("消息角色或 content 不符合预期")
    end = messages[-1]
    if (end["role"] != "assistant" or end["content"] or end.get("reasoning_content")
            or end.get("tool_calls")):
        raise ValueError("末尾不是空 assistant 占位，请检查数据版本")
    history = messages[:-1]
    schemas = []
    for message in history:
        tools = message.get("tools")
        if tools:
            if isinstance(tools, str):
                tools = json.loads(tools)
            if message["role"] != "system" or not isinstance(tools, list):
                raise ValueError("工具定义不符合预期")
            schemas.extend(tools)
    gt = row["gt"] if agent else []
    if not isinstance(gt, list):
        raise ValueError("gt 应为列表")
    # 只比较原始结构。保留历史消息的所有字段与顺序，不包含独立的 gt。
    return fingerprint(history), history, schemas, gt


def audit(path, agent):
    counts = Counter()
    gt_sizes, prompts, tools = Counter(), set(), Counter()
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for number, line in enumerate(stream, 1):
            sha.update(line)
            try:
                key, history, schemas, gt = prompt_info(json.loads(line), agent)
                names = {s["function"]["name"] for s in schemas}
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"{path.name} 第 {number} 行异常：{exc}") from exc
            prompts.add(key)
            counts["rows"] += 1
            counts["ends_before_placeholder_not_user"] += history[-1]["role"] != "user"
            counts["multi_user_turns"] += sum(m["role"] == "user" for m in history) > 1
            counts["with_tools"] += bool(schemas)
            counts["with_gt"] += bool(gt)
            counts["tools_gt_presence_mismatch"] += bool(schemas) != bool(gt)
            counts["without_tools_or_gt"] += not schemas and not gt
            gt_sizes[len(gt)] += 1
            tools.update(sorted(names))
    if not prompts:
        raise ValueError(f"{path.name} 没有样本")
    report = dict(sha256=sha.hexdigest(), **counts, unique_prompts=len(prompts),
                  duplicate_rows=counts["rows"] - len(prompts),
                  gt_item_counts=dict(sorted(gt_sizes.items())), declared_tool_rows=dict(tools))
    return report, prompts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/repro/full"))
    parser.add_argument("--output", type=Path, help="可选，保存汇总数字，不写入原始对话")
    args = parser.parse_args()
    rlaif, first = audit(args.data_dir / "rlaif.jsonl", False)
    agent, second = audit(args.data_dir / "agent_rl.jsonl", True)
    report = dict(schema="minimind-rl-audit-v1", rlaif=rlaif, agent_rl=agent,
                  shared_unique_prompts=len(first & second))
    result = json.dumps(report, indent=2, ensure_ascii=False)
    print(result)
    if args.output:
        if args.output.resolve() in {(args.data_dir / x).resolve()
                                     for x in ("rlaif.jsonl", "agent_rl.jsonl")}:
            parser.error("汇总文件不能覆盖原始数据")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
