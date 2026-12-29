"""在 Linux GPU 上按报告中的原始前缀复测，保留已有的生成记录。"""
import argparse
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent / "results/base_continuations.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="手写 Dense 的纯 state_dict")
    parser.add_argument("--stage", required=True, help="显示名称，如 Base、SFT")
    parser.add_argument("--output", type=Path, required=True, help="新 JSON 文件，不覆盖已有结果")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"文件已存在，请换一个输出文件名：{args.output}")

    import torch
    from tokenizers import Tokenizer
    from assembly_lab import MiniMindForCausalLM

    reference = json.loads(BASE.read_text(encoding="utf-8"))
    settings = reference["settings"]
    tokenizer_path = Path("tokenizers/minimind/tokenizer.json")
    if hashlib.sha256(tokenizer_path.read_bytes()).hexdigest() != settings["tokenizer_sha256"]:
        raise ValueError("tokenizer.json 与预训练时不同，请检查分词器")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    model = MiniMindForCausalLM()
    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.cuda().eval()

    with args.weights.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    results = dict(stage=args.stage, source="eval_continuations.py", weights=args.weights.name,
                   weights_sha256=digest, settings=settings, samples=[])
    with torch.inference_mode():
        for example in reference["samples"]:
            prompt = example["prompt"]
            ids = [settings["bos_token_id"]] + tokenizer.encode(prompt, add_special_tokens=False).ids
            x = torch.tensor([ids], device="cuda")
            y = model.generate(input_ids=x, **settings["generation"])
            new_ids = y[0, len(ids):].tolist()
            text = tokenizer.decode(new_ids, skip_special_tokens=True)
            eos = bool(new_ids and new_ids[-1] == settings["generation"]["eos_token_id"])
            results["samples"].append(dict(id=example["id"], prompt=prompt, completion=text,
                                           generated_ids=new_ids, ended_with_eos=eos))
            print(f'[{example["id"]}] {prompt}\n{text}\n')

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print("已保存", args.output)


if __name__ == "__main__":
    main()
