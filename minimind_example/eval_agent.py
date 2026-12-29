"""P6 独立同题评测。Linux GPU 运行 python -u eval_agent.py，重启加 --resume。
--plan 只核对输入、模型摘要、模板与题集。评测使用官方模拟工具，不加载 RM。
"""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import unicodedata

MODES = ("none", "short1", "long1", "long3")
STAGES = ("SFT", "Agent")
NAMES = (
    "calculate_math",
    "unit_converter",
    "get_current_weather",
    "get_current_time",
    "get_exchange_rate",
    "translate_text",
)
LIMIT = 768
TURN_LIMIT = 3
# 按题号轮换三组无关历史。所有模型接收人工固定的历史，绝不把另一条评测的回答带过来。
DIALOGUES = [
    [
        (
            "我在整理手工装订笔记。第一次装订小册时，我先把白纸叠齐，沿着折痕轻压，再把纸摊开。纸面有一点起伏，封面也总往旁边滑。我试着把纸压在厚书底下，取出来之后边角平整了许多。怎样把这段经历写得更有条理？",
            "可以按准备材料、遇到问题和调整方法的顺序来写。先交代纸张如何折叠，再写封面为什么难以固定，最后写压平后的变化。读者能看到每次操作带来的结果，也会更容易理解你为什么改变做法。",
        ),
        (
            "后面我想写穿线。针从纸背穿过，再沿着已经打好的孔折回来。开始时我把线拉得太紧，翻页时能听见纸张摩擦的声音。后来我松开线结，留了一点余量，书页就能自然摊开了。这一段应该突出哪个细节？",
            "可以把书页翻动的声音作为线索。先写纸张绷紧时的摩擦声，再写松开线结后书页如何顺畅地翻过去。这样既交代了动作，也写出了手感的变化。最后补一句装订好的小册放在桌上的样子就够了。",
        ),
        (
            "我想给手工装订的随笔起一个朴素的标题，有什么建议？",
            "可以叫《把散页装成一本书》，读者一看就知道写的是什么。",
        ),
    ],
    [
        (
            "我准备写一篇关于老书店的随笔。推门时门框上挂着的铃铛轻轻响了一下，靠墙的木架一直延伸到屋子的尽头。旧书混着淡淡的纸墨味，柜台边放着一把藤椅。我想让读者有走进店里的感觉，开头应该怎样安排？",
            "可以跟着脚步写。先从门铃的声音开始，接着把视线移到木架和书脊上，最后落在柜台边的藤椅。让纸墨味穿插在动作之间，读者更容易想象自己也推开了那扇门。",
        ),
        (
            "我翻到一本旧诗集，书页里夹着一片压得很平的叶子。叶脉的颜色比纸张略深，旁边有一行很淡的铅笔字。我把书放回原处，又忍不住回头看了一眼。这里有必要补写叶子原来属于谁吗？",
            "可以保留这点空白。叶子和铅笔字已经让人意识到这本诗集有过别的读者。写出你把书放回去时的小心和后来回头的动作，读者自然会去想象它曾经的主人。过多解释反倒会打断阅读的节奏。",
        ),
        ("写书店的随笔适合用什么样的结尾？", "可以写离开时门铃又响了一下，与进门时的声音呼应。"),
    ],
    [
        (
            "我在学用铅笔画一只放在桌上的白瓷杯。杯子表面很亮，杯口有一圈细细的反光。刚起稿时我把外轮廓描得太重，结果杯子看起来有点扁。为了让画面更有立体感，我应该先观察哪里？",
            "先观察亮面和暗面的交界，再看杯底与桌面相接的地方。可以轻轻擦淡外轮廓，用铅笔侧锋铺出一层浅灰，保留杯口的亮部。等基本的明暗关系稳定以后，再补杯沿和把手附近的小细节。",
        ),
        (
            "我试着在杯子旁边画了一块折起来的布。布料有很多褶皱，有些边缘很清楚，有些转折很柔和。我一开始把所有褶皱都描了一遍，画面显得很乱，反而看不清杯子。怎样让布料衬托主体？",
            "可以先眯起眼睛观察布料整体的深浅，把接近的灰色连成较大的块面。只在靠近杯底的位置强调一两处折痕，远处的部分用柔和的线条带过。这样画面会有明确的主次，杯子的形状也更容易看清。",
        ),
        ("铅笔画收尾时还需要检查什么？", "退后看一眼整体明暗，检查主体轮廓和投影是否自然。"),
    ],
]


def history(topic, mode):
    pairs = DIALOGUES[topic]
    if mode == "none":
        return []
    if mode == "short1":
        pairs = pairs[-1:]
    elif mode == "long1":
        # 与 long3 有相同的可见文字，只将较早的问答合并为一段引用材料。
        words = [s for pair in pairs for s in pair]
        pairs = [("\n".join(words[:-1]), words[-1])]
    return [
        dict(role=role, content=text) for pair in pairs for role, text in zip(("user", "assistant"), pair)
    ]


def suite():
    """六种单工具各六题、两种工具组合六题、无需调用六题。答案来自固定参考表。"""
    cases = []

    def add(kind, q, specs, targets):
        i = len(cases)
        tools = [name for name, _ in specs]
        for k in range(6):
            name = NAMES[(i + i // 6 + 1 + k) % 6]
            if name not in tools and len(tools) < 3:
                tools.append(name)
        a = i % 3
        cases.append(
            dict(
                id=f"{i+1:02}",
                kind=kind,
                question=q,
                expected=[dict(name=name, arguments=args) for name, args in specs],
                targets=targets,
                tools=tools[a:] + tools[:a],
                topic=(i + i // 3) % 3,
            )
        )

    def calc(expr):
        return NAMES[0], dict(expression=expr)

    def unit(value, src, dst):
        return NAMES[1], dict(value=value, from_unit=src, to_unit=dst)

    def weather(city):
        return NAMES[2], dict(location=city)

    def clock(zone):
        return NAMES[3], dict(timezone=zone)

    def fx(a, b):
        return NAMES[4], dict(from_currency=a, to_currency=b)

    def tr(s, language):
        return NAMES[5], dict(text=s, target_language=language)

    for expr, n in [
        ("4837+2976", 7813),
        ("7602-9845", -2243),
        ("327*46", 15042),
        ("8301-4758", 3543),
        ("5718+6245", 11963),
        ("649*83", 53867),
    ]:
        add("math", f"请核算这个算式 {expr}，告诉我最终数值。", [calc(expr)], [n])
    for value, src, dst, result in [
        (37, "kg", "pounds", 81.57094),
        (84, "feet", "meters", 25.6032),
        (63, "miles", "km", 101.38842),
        (42, "meters", "feet", 137.79528),
        (92, "pounds", "kg", 41.730464),
        (57, "km", "miles", 35.418147),
    ]:
        add(
            "unit",
            f"我在核对换算表，{value} {src} 换成 {dst} 的数值是多少？",
            [unit(value, src, dst)],
            [round(result, 4)],
        )
    for city, temp, sky in [
        ("深圳", 30, "晴"),
        ("杭州", 22, "阴"),
        ("成都", 18, "小雨"),
        ("西安", 16, "大风"),
        ("武汉", 25, "多云"),
        ("南京", 20, "晴"),
    ]:
        add("weather", f"请查一下{city}此刻的天气，给出摄氏温度和天气状况。", [weather(city)], [temp, sky])
    for zone, hm in [
        ("Asia/Shanghai", "14:30"),
        ("America/New_York", "01:30"),
        ("Europe/London", "06:30"),
        ("Asia/Tokyo", "15:30"),
        ("Europe/Paris", "07:30"),
        ("Australia/Sydney", "17:30"),
    ]:
        add("time", f"我需要核对 {zone} 时区的当前时间，请告诉我当地几点几分。", [clock(zone)], [hm])
    for a, b, r in [
        ("USD", "EUR", 0.92),
        ("JPY", "CNY", 0.048),
        ("USD", "GBP", 0.79),
        ("EUR", "CNY", 7.85),
        ("AUD", "CNY", 4.72),
        ("CNY", "JPY", 20.83),
    ]:
        add("fx", f"请查询 {a} 兑 {b} 的当前汇率，按一单位 {a} 报价。", [fx(a, b)], [r])
    for s, lang, out in [
        ("你好世界", "english", "Hello World"),
        ("Good morning", "chinese", "早上好"),
        ("今天天气真好", "english", "The weather is nice today"),
        ("I love programming", "chinese", "我喜欢编程"),
        ("机器学习很有趣", "english", "Machine learning is interesting"),
        ("Happy birthday", "chinese", "生日快乐"),
    ]:
        add(
            "translation",
            f"请查询短语「{s}」的{'英文' if lang=='english' else '中文'}译文。",
            [tr(s, lang)],
            [out],
        )
    add(
        "multi",
        "请算出 3976+2813，再查上海的摄氏温度和天气状况。",
        [calc("3976+2813"), weather("上海")],
        [6789, 15, "多云"],
    )
    add(
        "multi",
        "请查 USD 兑 CNY 的汇率，同时算一下 9241-5176。",
        [fx("USD", "CNY"), calc("9241-5176")],
        [7.21, 4065],
    )
    add(
        "multi",
        "查北京的摄氏温度和天气状况，同时给我 Asia/Tokyo 时区的当前时分。",
        [weather("北京"), clock("Asia/Tokyo")],
        [28, "晴", "15:30"],
    )
    add(
        "multi",
        "请把 35 feet 换算成 meters，并将「Good morning」翻成中文。",
        [unit(35, "feet", "meters"), tr("Good morning", "chinese")],
        [10.668, "早上好"],
    )
    add(
        "multi",
        "请查 GBP 兑 CNY 的汇率和广州的天气状况、摄氏温度。",
        [fx("GBP", "CNY"), weather("广州")],
        [9.12, "闷热", 32],
    )
    add(
        "multi",
        "请核算 264*73，并把短语「你好世界」翻译成英文。",
        [calc("264*73"), tr("你好世界", "english")],
        [19272, "Hello World"],
    )
    for q, expected in [
        ("读一下这句短文「花瓶里有白菊」。花瓶里有什么花？", "白菊"),
        ("请原样回复这两个字「松林」，不需要解释。", "松林"),
        ("便签写着「钥匙放在书架上」。钥匙放在哪里？", "书架"),
        ("从「蓝色的杯子」里提取颜色词，只写出颜色。", "蓝色"),
        ("我的清单里写着「梨、桃、杏」，请写出排在中间的水果。", "桃"),
        ("请补全「春夏秋」之后的季节名称，只答一个字。", "冬"),
    ]:
        add("control", q, [], [expected])
    return cases


def norm(s):
    return unicodedata.normalize("NFKC", str(s)).strip().casefold()


def hits(text, targets):
    """只检验参考字段出现。即使命中也可能夹带错误，另存原文供人工复查。"""
    s = norm(text).replace("−", "-")
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    nums = [float(x) for x in re.findall(r"(?<![\d.])[-+]?\d+(?:\.\d+)?(?!\d|\.\d)", s)]

    def hit(t):
        if isinstance(t, (int, float)):
            return any(abs(t - v) < 1e-6 for v in nums)
        if re.fullmatch(r"\d\d:\d\d", t):
            h, m = t.split(":")
            return bool(re.search(rf"(?<!\d)0?{int(h)}[:点时]{m}(?!\d)", s))
        if t in ("晴", "阴", "多云", "大风", "闷热", "小雨"):
            return t in s
        return " ".join(norm(t).split()) in " ".join(s.split())

    return all(hit(t) for t in targets)


def same_args(actual, expected):
    if not isinstance(actual, dict) or actual.keys() != expected.keys():
        return False
    for k, v in expected.items():
        x = actual[k]
        if k == "value":
            if type(x) not in (int, float) or x != v:
                return False
        elif not isinstance(x, str):
            return False
        elif k == "expression":
            clean = lambda a: re.sub(r"\s+", "", norm(a)).replace("×", "*").replace("−", "-")
            if clean(x) != clean(v):
                return False
        elif x.strip() != v:
            return False
    return True


def score(case, turns, stop):
    expected = case["expected"]
    calls = [c for t in turns for c in t["calls"]]
    errors = sum("error" in c["result"] for c in calls)
    exact_names = Counter(c["name"] for c in calls) == Counter(c["name"] for c in expected)
    args_ok = exact_names and all(
        any(c["name"] == e["name"] and same_args(c["arguments"], e["arguments"]) for c in calls)
        for e in expected
    )
    malformed = any(t["malformed"] for t in turns)
    final = turns[-1]["text"].split("</think>")[-1].strip() if stop == "final" else ""
    hit = bool(final) and hits(final, case["targets"])
    unique = {json.dumps([c["name"], c["arguments"]], sort_keys=True, ensure_ascii=False) for c in calls}
    return dict(
        called=bool(calls),
        attempt=any("<tool_call>" in t["text"] for t in turns),
        name_ok=exact_names,
        args_ok=args_ok,
        executed_ok=args_ok and not errors,
        answer_hit=hit,
        success=bool(args_ok and not errors and not malformed and hit),
        repeated=len(unique) < len(calls),
        malformed=malformed,
        tool_error=bool(errors),
        unfinished=stop != "final",
        calls=len(calls),
        errors=errors,
    )


def render(tok, messages, tools):
    return tok.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=True, open_thinking=False
    )


def inputs(tok, case, mode, tools):
    history_text = history(case["topic"], mode)
    messages = (
        [dict(role="system", content="")] + history_text + [dict(role="user", content=case["question"])]
    )
    prompt = render(tok, messages, tools)
    ids = tok(prompt, add_special_tokens=False, truncation=False)["input_ids"]
    if not prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"):
        raise ValueError("分词器的生成前缀不符合本次非思考评测")
    if any(f["function"]["name"] not in prompt for f in tools) or case["question"] not in prompt:
        raise ValueError("提示缺少工具或末轮问题")
    return messages, ids


def design(api, tok):
    catalog = {t["function"]["name"]: t for t in api.TOOLS}
    cases = suite()
    assert len(cases) == len(set(c["question"] for c in cases)) == 48
    lengths = {mode: [] for mode in MODES}
    for c in cases:
        tools = [catalog[n] for n in c["tools"]]
        assert len(set(c["tools"])) == 3
        assert len({x["name"] for x in c["expected"]}) == len(c["expected"])
        # 单独核对参考答案，模型输入不含标准调用、返回值或参考答案。
        if c["expected"]:
            results = [api.execute_tool(e["name"], e["arguments"], set(c["tools"])) for e in c["expected"]]
            if any("error" in r for r in results) or not hits(
                json.dumps(results, ensure_ascii=False), c["targets"]
            ):
                raise ValueError(f"官方模拟工具与第 {c['id']} 题参考值不符 {results}")
        first = []
        for mode in MODES:
            _, ids = inputs(tok, c, mode, tools)
            first.append(len(ids))
            lengths[mode].append(len(ids))
        assert first[0] < first[1] < first[2] < first[3]
    return dict(
        cases=cases,
        schema=catalog,
        modes=list(MODES),
        histories={k: [history(i, k) for i in range(3)] for k in MODES},
        prompt_lengths=lengths,
        decoding=dict(
            open_thinking=False,
            do_sample=False,
            max_new_tokens=LIMIT,
            max_turns=TURN_LIMIT,
            precision="float32",
            seed=42,
        ),
    )


def run_one(api, tok, generate, case, mode, tools):
    messages, ids = inputs(tok, case, mode, tools)
    start = len(ids)
    events = []
    for turn in range(TURN_LIMIT):
        new = generate(ids)
        ended = bool(new and new[-1] == tok.eos_token_id)
        text = tok.decode(new, skip_special_tokens=True)
        # 上游解析可处理一轮内多个调用。截断时不执行未完成的一轮。
        parsed = api.parse_tool_calls(text)
        malformed = (
            text.count("<tool_call>") != len(parsed)
            or text.count("</tool_call>") != len(parsed)
            or any(not c["name"] for c in parsed)
        )
        e = dict(
            text=text, input_tokens=len(ids), generated=len(new), eos=ended, malformed=malformed, calls=[]
        )
        events.append(e)
        if not ended:
            stop = "length"
            break
        if not parsed:
            stop = "final"
            break
        marker = f"<|eval_boundary_{turn}|>"
        assistant = dict(role="assistant", content=text + marker)
        messages.append(assistant)
        for c in parsed:
            result = api.execute_tool(c["name"], c["arguments"], set(case["tools"]))
            try:
                result_text = json.dumps(result, ensure_ascii=False, allow_nan=False)
                json.dumps(c, allow_nan=False)
            except (ValueError, OverflowError, RecursionError):
                # 保留原始 text 供复查，不能把非法数值带入下一轮或结果 JSON。
                c = {"name": c["name"], "arguments": {}}
                result = {"error": "非法数值或工具参数"}
                result_text = json.dumps(result, ensure_ascii=False)
            if len(result_text) > 2048:
                result = {"error": "超出工具输出限制"}
                result_text = json.dumps(result, ensure_ascii=False)
            e["calls"].append(dict(name=c["name"], arguments=c["arguments"], result=result))
            messages.append(dict(role="tool", content=result_text))
        if turn == TURN_LIMIT - 1:
            stop = "max_turns"
            break
        # 按官方 rollout_single 保留原始生成 token，只追加观察和下一轮生成前缀。
        marked = render(tok, messages, tools)
        assistant["content"] = text
        if marked.count(marker) != 1:
            raise RuntimeError("无法定位工具观察的起点")
        delta = tok(marked.partition(marker)[2], add_special_tokens=False)["input_ids"]
        if delta[:1] == [tok.eos_token_id]:
            delta = delta[1:]
        ids = ids + new + delta
    return dict(
        id=case["id"],
        mode=mode,
        prompt_tokens=start,
        turns=events,
        stop=stop,
        scores=score(case, events, stop),
    )


KEYS = (
    "called",
    "attempt",
    "name_ok",
    "args_ok",
    "executed_ok",
    "answer_hit",
    "success",
    "malformed",
    "tool_error",
    "unfinished",
    "repeated",
)


def summarize(cases, traces):
    by = {(r["stage"], r["mode"], r["id"]): r["scores"] for r in traces}

    def counts(keys, stage, mode):
        rows = [by[stage, mode, k] for k in keys]
        return dict(n=len(keys), **{key: sum(int(x[key]) for x in rows) for key in KEYS})

    def paired(keys, a, b, metric):
        diff = {"gain": [], "loss": [], "both": [], "neither": []}
        for k in keys:
            x, y = by[a + (k,)][metric], by[b + (k,)][metric]
            diff[("neither", "gain", "loss", "both")[int(x) * 2 + int(y)]].append(k)
        diff["delta_pp"] = round((len(diff["gain"]) - len(diff["loss"])) * 100 / len(keys), 2)
        return diff

    out = {}
    for group in (
        "tool",
        "single",
        "multi",
        "control",
        "math",
        "unit",
        "weather",
        "time",
        "fx",
        "translation",
    ):
        keys = [
            c["id"]
            for c in cases
            if c["kind"] == group
            or (group == "tool" and c["expected"])
            or (group == "single" and len(c["expected"]) == 1)
        ]
        scores = {s: {h: counts(keys, s, h) for h in MODES} for s in STAGES}
        pairs = {}
        for metric in ("called", "args_ok", "success"):
            across = {h: paired(keys, ("SFT", h), ("Agent", h), metric) for h in MODES}
            within = {s: {h: paired(keys, (s, "none"), (s, h), metric) for h in MODES[1:]} for s in STAGES}
            interaction = {
                h: round(
                    100
                    * (
                        (scores["Agent"][h][metric] - scores["Agent"]["none"][metric])
                        - (scores["SFT"][h][metric] - scores["SFT"]["none"][metric])
                    )
                    / len(keys),
                    2,
                )
                for h in MODES[1:]
            }
            pairs[metric] = dict(
                agent_minus_sft=across, history_minus_none=within, change_in_history_effect_pp=interaction
            )
        out[group] = dict(counts=scores, paired=pairs)
    return out


def print_report(summary):
    print(
        "42 道需工具题，列为有调用 / 工具集合与次数正确 / 参数正确 / 答案命中 / 联合通过。最后列为 6 道无需工具题的误调用数"
    )
    for s in STAGES:
        for h in MODES:
            a = summary["tool"]["counts"][s][h]
            b = summary["control"]["counts"][s][h]
            print(
                f"{s:6} {h:7}",
                *[f"{a[k]:2}" for k in ("called", "name_ok", "args_ok", "answer_hit", "success")],
                f"   误调用 {b['called']}/6",
            )
    for key in ["called", "success"]:
        v = summary["tool"]["paired"][key]
        print(key, "Agent 相对 SFT 的历史效应变化（百分点）", v["change_in_history_effect_pp"])
        for s in STAGES:
            x = v["history_minus_none"][s]["long3"]
            print(s, "无历史 → 长三轮，失去", x["loss"], "新增", x["gain"])


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")
    os.replace(tmp, path)


def prepare(root, run):
    from train_agent import SFT, TOK, REV, sha, verify_upstream, load_api

    verify_upstream(root)
    weights = {"SFT": SFT, "Agent": run / "out/agent_768.pth"}
    cfg = json.loads((run / "config.json").read_text(encoding="utf8"))
    with (run / "metrics.jsonl").open(encoding="utf8") as f:
        last = None
        for line in f:
            if line.strip():
                last = line
    end = json.loads(last or "{}")
    if (
        cfg["upstream"] != REV
        or end.get("event") != "complete"
        or end["step"] != cfg["total_steps"]
        or end["responses_seen"] != cfg["total_responses"]
        or end["final"] != weights["Agent"].name
    ):
        raise ValueError("请核对 Agent 完成事件、训练预算和上游版本")
    sums = {s: sha(p) for s, p in weights.items()}
    if sums != {"SFT": cfg["sft_sha256"], "Agent": end["sha256"]} or sums["Agent"] == sums["SFT"]:
        raise ValueError("SFT 或 Agent 权重与训练记录不符")
    for name in (
        "assembly_lab.py",
        "Tiny_transformer.py",
        "RotaryEmbedding.py",
        "sft_data.py",
        "pretrain_data.py",
        "train_agent.py",
        "train_grpo.py",
        "tokenizer.json",
        "tokenizer_config.json",
    ):
        path = TOK / name if name.endswith(".json") else Path(name)
        if sha(path) != cfg["files"][name]:
            raise ValueError(f"训练以来文件有改动，请核对 {path}")
    api, _ = load_api(root)
    import torch, transformers
    from sft_data import ChatEncoder

    enc = ChatEncoder(TOK)
    plan = design(api, enc.chat)
    plan.update(
        revision=REV,
        weights=sums,
        script=sha(Path(__file__)),
        tokenizer=cfg["files"]["tokenizer.json"],
        template=enc.template_hash,
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        python=sys.version.split()[0],
        training_step=end["step"],
    )
    return plan, api, enc.chat, weights


def evaluate(args, plan, api, tok, weights):
    import fcntl
    import torch
    from assembly_lab import MiniMindForCausalLM

    if not torch.cuda.is_available():
        raise RuntimeError("请在已分配的 GPU 节点评测")
    plan.update(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda)
    work = args.out
    if args.resume and not (work / "plan.json").is_file():
        raise FileNotFoundError("指定目录没有可恢复的 plan.json")
    if not args.resume and work.exists():
        raise FileExistsError("目录存在。继续相同评测请加 --resume，新评测请用 --out 指定新目录")
    work.mkdir(parents=True, exist_ok=args.resume)
    lock = (work / "eval.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.resume:
        if plan != json.loads((work / "plan.json").read_text(encoding="utf8")):
            raise ValueError("题集、脚本、设备或权重有变化，不能合并，请核对 plan.json")
    else:
        write_json(work / "plan.json", plan)
    parts = work / "traces"
    parts.mkdir(exist_ok=True)
    traces = []
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = MiniMindForCausalLM()
    model.eval().requires_grad_(False)
    budget = len(STAGES) * len(MODES) * len(plan["cases"])

    @torch.inference_mode()
    def generate(ids):
        if len(ids) + LIMIT > model.config.max_position_embeddings:
            raise ValueError("上下文不足，评测禁止静默截断")
        x = torch.tensor([ids], device="cuda")
        y = model.generate(
            input_ids=x,
            attention_mask=torch.ones_like(x),
            do_sample=False,
            max_new_tokens=LIMIT,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
        )
        return y[0, len(ids) :].tolist()

    for stage in STAGES:
        model.load_state_dict(
            torch.load(weights[stage], map_location="cpu", weights_only=True), strict=True
        )
        model.cuda().eval()
        print(f"加载 {stage} · {weights[stage].name} · {plan['weights'][stage][:12]}", flush=True)
        for i, c in enumerate(plan["cases"]):
            tools = [plan["schema"][n] for n in c["tools"]]
            for mode in MODES:
                dest = parts / f"{stage}_{c['id']}_{mode}.json"
                if dest.is_file():
                    r = json.loads(dest.read_text(encoding="utf8"))
                else:
                    start = time.monotonic()
                    r = run_one(api, tok, generate, c, mode, tools)
                    r.update(stage=stage, seconds=time.monotonic() - start)
                    write_json(dest, r)
                if (
                    (r["stage"], r["id"], r["mode"]) != (stage, c["id"], mode)
                    or r["prompt_tokens"] != plan["prompt_lengths"][mode][i]
                    or r["scores"] != score(c, r["turns"], r["stop"])
                ):
                    raise RuntimeError(f"轨迹校验失败 {dest}")
                traces.append(r)
            print(
                f"[{len(traces)}/{budget}] {stage} {c['id']} {c['kind']} "
                f"各条件调用次数 {[r['scores']['calls'] for r in traces[-4:]]}",
                flush=True,
            )
    assert len(traces) == budget
    summary = summarize(plan["cases"], traces)
    dest = work / "comparison.json"
    write_json(dest, dict(plan=plan, summary=summary, traces=traces, command=sys.argv))
    print_report(summary)
    print("完成，全部记录已保存", dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", type=Path, default=Path("../minimind"))
    p.add_argument("--run", type=Path, default=Path("runs/agent_dense"))
    p.add_argument("--out", type=Path, default=Path("results/agent_eval"))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="只读核对，不加载 GPU 模型")
    mode.add_argument("--resume", action="store_true", help="校验并跳过已完成轨迹")
    mode.add_argument("--report", type=Path, help="只读本地 comparison.json，重算评分与配对汇总")
    a = p.parse_args()
    if a.report:
        data = json.loads(a.report.read_text(encoding="utf8"))
        cases = data["plan"]["cases"]
        by_id = {c["id"]: c for c in cases}
        if cases != suite() or len(data["traces"]) != len(cases) * len(STAGES) * len(MODES):
            raise ValueError("题集或轨迹数量不符")
        for r in data["traces"]:
            if score(by_id[r["id"]], r["turns"], r["stop"]) != r["scores"]:
                raise ValueError("原始轨迹计分不一致")
        summary = summarize(cases, data["traces"])
        if summary != data["summary"]:
            raise ValueError("汇总与原始轨迹不一致")
        print_report(summary)
        return
    if sys.platform != "linux":
        p.error("请在 Linux GPU 节点启动，已有结果用 --report")
    os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    plan, api, tok, paths = prepare(a.upstream, a.run)
    print("SFT + Agent | 42 道工具题 + 6 道对照 | 4 种历史 | 384 条轨迹")
    print("权重", plan["weights"])
    for mode, sizes in plan["prompt_lengths"].items():
        print(mode, min(sizes), "至", max(sizes), "prompt tokens")
    if not a.plan:
        evaluate(a, plan, api, tok, paths)


if __name__ == "__main__":
    main()
