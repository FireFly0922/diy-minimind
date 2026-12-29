"""准备 DIY-MiniMind 的官方数据与分词器。默认只下载完整预训练数据。
在 minimind_example 中运行 python -u prepare_assets.py --help。
"""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen


SOURCE = "96de8920ad12d888fb5c1c8ab4a42065f4c2ed98"
DATA_REV = "312afb4f76391145c6902f765bb51691c09a12f5"
REWARD_REV = "25f3593492ab4625ce00fce8c5e67802d6e702ca"
TOKENIZER = {
    "tokenizer.json": "71f32c68cf63a15355a8fc171b7594b3d41870fe0ddb54fc6aefa55f73a4a668",
    "tokenizer_config.json": "d7cd6a60c9f191c4f9ffec69b2eb289ad2f960366724f328b681ae1e46e4c110",
}
DATA = {
    "pretrain_t2t.jsonl": "31efc9a6fa7430769c0e78cde1c8ec0273ac7bbad20614c0ee58bccef327cc9d",
    "sft_t2t.jsonl": "b5dab3d590b3b4ae3bfeec891ba0c76b0de5acbec4f4b078dcd3912eb1735c79",
    "rlaif.jsonl": "8c6634db971fa34b0217f7db4f7c30684f57d20bbb771eb717f1b5aeacb089ba",
    "agent_rl.jsonl": "cb96bcc8096aecc5eccaab858f75d5ace1dc22da2302c2230457e29744a761ab",
}
REWARD = {
    "config.json": "a50c39e11d22fb4250c2fa82724dbd59c8b2b1885fa85ca4565b4f710dc0c957",
    "configuration_internlm2.py": "8b645f86e6a6bf9895eff775718fc85454da6c15c275bc28bf8fc54d1fc7f74c",
    "modeling_internlm2.py": "32114decf3b8e21af96ed5327f77d8cdefb2a96d26af4a1ed63af45f14572656",
    "model-00001-of-00002.safetensors": "b0cbcdad5899d93dd653a4bf7fdf65e1d9668aaf61c0d5d41be1529e96b902ea",
    "model-00002-of-00002.safetensors": "6421a9ec59b5e7b127c1b99fb80b88e5e013a9f2769a2f3000b8c99c99ad4630",
    "model.safetensors.index.json": "d59589bef9aed26422d6475c4bba85aa8703197c50dbc0abf814a53434df3ffd",
    "special_tokens_map.json": "54252d86e6290c9ee9eca79f767668edb03b72cb745ba9aa49902d6ea780d11c",
    "tokenization_internlm2.py": "444d4c2b0da158e61c34b3c727943f0ad454770c74b307f4d881f03603335eef",
    "tokenization_internlm2_fast.py": "1fe5f033032afc400b9b8b0274f16efd57c6ebaab46a2f6fe9f961afb868ae10",
    "tokenizer.model": "f868398fc4e05ee1e8aeba95ddf18ddcc45b8bce55d5093bead5bbf80429b48b",
    "tokenizer_config.json": "49e72c79132f88a490e8c66f4d493ed954520ea2be46cd71e2c94c458ce00784",
}
STAGES = {"pretrain": "pretrain_t2t.jsonl", "sft": "sft_t2t.jsonl",
          "grpo": "rlaif.jsonl", "agent": "agent_rl.jsonl"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def get_file(path, group, expected):
    path.parent.mkdir(parents=True, exist_ok=True)
    if group == "tokenizer":
        url = f"https://raw.githubusercontent.com/jingyaogong/minimind/{SOURCE}/model/{path.name}"
        with urlopen(url, timeout=60) as source:
            raw = source.read()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"分词器下载内容校验失败：{path.name}")
        with path.open("xb") as stream:
            stream.write(raw)
        return
    from huggingface_hub import hf_hub_download
    repo, kind, version = (
        ("jingyaogong/minimind_dataset", "dataset", DATA_REV) if group == "data"
        else ("internlm/internlm2-1_8b-reward", "model", REWARD_REV)
    )
    hf_hub_download(repo_id=repo, repo_type=kind, revision=version, filename=path.name,
                    local_dir=path.parent, headers={"Accept-Encoding": "identity"})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=[*STAGES, "all"], default="pretrain",
                   help="选择单个阶段或四份完整 JSONL。奖励模型需另加 --reward")
    p.add_argument("--reward", action="store_true", help="另下载 RL 奖励模型文件，不导入或执行其代码")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="只校验所选本地文件，不联网、不写入")
    mode.add_argument("--list", action="store_true", help="只显示文件清单")
    args = p.parse_args()
    data = DATA if args.stage == "all" else {STAGES[args.stage]: DATA[STAGES[args.stage]]}
    groups = [("tokenizer", Path("tokenizers/minimind"), TOKENIZER),
              ("data", Path("dataset/repro/full"), data)]
    if args.reward:
        groups.append(("reward", Path("dataset/repro/reward"), REWARD))
    for group, folder, checks in groups:
        for name, expected in checks.items():
            path = folder / name
            if args.list:
                print(path)
                continue
            if not path.exists():
                if args.verify:
                    raise FileNotFoundError(path)
                print("下载", path, flush=True)
                get_file(path, group, expected)
            print("校验", path, flush=True)
            if digest(path) != expected:
                raise ValueError(f"SHA-256 不匹配：{path}。请检查文件版本或传输是否完整，原文件已保留。")
        # 预处理器会读取此清单。在已有实验目录中保留原清单。
        manifest = folder / "SHA256SUMS"
        if not (args.list or args.verify or manifest.exists()):
            with manifest.open("x", encoding="ascii", newline="\n") as out:
                for name, expected in checks.items():
                    out.write(f"{expected}  {name}\n")
    if not args.list:
        print("PASS: SHA-256", sum(len(checks) for _, _, checks in groups), "files")


if __name__ == "__main__":
    main()
