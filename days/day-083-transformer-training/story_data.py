"""按需下载 TinyStories 的小型子集，按故事分开，生成可复现的词级训练数据。

只读取固定版本文本的前部，凑够符合长度要求的故事就关闭网络连接；
不下载 1.92 GB 的完整训练集。数据和模型都保留在本机，不提交到 Git。

学习时可先读 tokenize → load_data → collate，理解“文字 → Token → ID → 输入/目标”。
stream_stories、collect、prepare_data 负责获取和核对数据，不参与模型的参数更新。
"""

from collections import Counter
import codecs
import hashlib
import json
from pathlib import Path
import re
from urllib.request import urlopen

import torch
from torch.nn.utils.rnn import pad_sequence


# 固定版本而不是使用可能变化的最新版本，让同样的筛选规则有明确的数据来源。
REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
BASE_URL = f"https://huggingface.co/datasets/roneneldan/TinyStories/resolve/{REVISION}"
DATA_DIR = Path(__file__).resolve().parent / "data/tinystories"
SPECIAL = ["<pad>", "<bos>", "<eos>", "<unk>"]
# 四个特殊 Token 始终占用前四个 ID；模型、损失、生成程序共同使用这份约定。
PAD, BOS, EOS, UNK = range(4)
# 第一部分保留英文单词、数字及 don't 这样的缩写，第二部分单独匹配标点。
TOKEN_PATTERN = re.compile(r"\w+(?:'\w+)*|[^\w\s]", re.UNICODE)


def tokenize(text):
    """输入一篇原始文字，返回单词、数字、标点组成的列表，尚未转换成 ID。

    例如 'Lily ran.' 变为 ['lily', 'ran', '.']。统一小写及弯引号，
    让仅有大小写或引号写法差异的内容使用相同的 Token。这不是 BPE 分词。
    """
    normalized = text.lower().replace("’", "'").replace("“", '"').replace("”", '"')
    return TOKEN_PATTERN.findall(normalized)


def stream_stories(url):
    """逐篇产生 (源记录编号, 故事正文)，不把整个远程文件读入内存。

    yield 每次交出一篇故事后暂停；调用方再次取数据时继续读取。
    调用方收集够数量后关闭生成器，也会关闭 with 管理的网络连接。
    """
    # 网络分块可能正好切在一个 UTF-8 字符中间；增量解码器保留尚未完整的字节。
    decoder = codecs.getincrementaldecoder("utf-8")()
    buffer = ""
    row = 0
    with urlopen(url, timeout=120) as response:
        while chunk := response.read(256 * 1024):
            buffer += decoder.decode(chunk)
            # 一次网络读取可能有多篇故事，也可能只有半篇；只交出分隔符前的完整记录。
            while "<|endoftext|>" in buffer:
                story, buffer = buffer.split("<|endoftext|>", 1)
                if story.strip():
                    yield row, story.strip()
                    row += 1


def collect(url, count, seen):
    """筛选 count 篇长度合适且未重复的短故事，返回记录列表和扫描过的源记录数。

    seen 是调用方传入、由训练/验证/测试共同使用的集合；本函数会加入新指纹。
    正文超出 20–127 个 Token 就跳过整篇，不把长故事截成短故事。
    """
    records = []
    stream = stream_stories(url)
    scanned = 0
    try:
        for row, text in stream:
            scanned = row + 1
            words = tokenize(text)
            # 比较规范化后的内容，而非原文大小写。指纹用于识别重复，不是模型输入。
            fingerprint = hashlib.sha256(" ".join(words).encode()).hexdigest()
            if not 20 <= len(words) <= 127 or fingerprint in seen:
                continue
            seen.add(fingerprint)
            records.append({"source_row": row, "text": text})
            if len(records) % 10000 == 0:
                print(f"已选 {len(records):,} 篇，已读取 {scanned:,} 篇源故事", flush=True)
            if len(records) == count:
                return records, scanned
    finally:
        # 即使在凑够数量时提前 return，也及时结束网络读取。
        stream.close()
    raise ValueError(f"只找到 {len(records)} 篇合格故事，少于需要的 {count} 篇")


def prepare_data(directory=DATA_DIR):
    """准备本地故事文件，返回记录来源、筛选规则、数量和校验值的 manifest 字典。

    已准备过则核对文件 SHA-256 后复用；首次运行才下载和筛选。
    该函数不建立词表、不训练模型。JSONL 文件每行保存一篇记录。
    """
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        for name, metadata in manifest["files"].items():
            raw = (directory / name).read_bytes()
            # 校验现有文件仍与原先记录一致，避免误把改过的数据当作同一次实验输入。
            if hashlib.sha256(raw).hexdigest() != metadata["sha256"]:
                raise ValueError(f"本地数据校验失败：{name}")
        return manifest
    seen = set()
    train_url = BASE_URL + "/TinyStories-train.txt"
    validation_url = BASE_URL + "/TinyStories-valid.txt"
    training, scanned_train = collect(train_url, 50000, seen)
    # 复用 seen，排除与训练内容重复的记录；再把官方 valid 中所选故事分成两组。
    # 验证集用于选择保存哪一步的模型，测试集用于选定之后的最终评估。
    heldout, scanned_valid = collect(validation_url, 1000, seen)
    splits = {"train": training, "validation": heldout[:500], "test": heldout[500:]}
    files = {}
    for name, records in splits.items():
        # 保存原始正文，稍后 load_data 才切词；文件哈希用于核对这份数据本身。
        raw = ("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n").encode()
        filename = name + ".jsonl"
        (directory / filename).write_bytes(raw)
        files[filename] = {"stories": len(records), "bytes": len(raw),
                           "sha256": hashlib.sha256(raw).hexdigest()}
    manifest = {"dataset": "roneneldan/TinyStories", "revision": REVISION,
                "train_url": train_url, "heldout_url": validation_url,
                "files": files, "scanned_train_rows": scanned_train,
                "scanned_heldout_rows": scanned_valid,
                "selection": "源文件顺序；规范化正文去重；完整故事正文 20–127 个 Token；不截断故事",
                "split_rule": "官方 train 取训练；官方 valid 取验证和测试，三组正文去重互斥",
                "text_token_min": 20, "text_token_max": 127}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"数据已保存：{directory}，共 {sum(f['bytes'] for f in files.values()) / 1e6:.2f} MB", flush=True)
    return manifest


def load_data(directory=DATA_DIR, vocab_limit=4096):
    """只用训练故事建立常用词表，将完整故事编码为 BOS、正文、EOS。

    返回 (encoded, vocabulary, metadata)：
    encoded['train'/'validation'/'test'] 是整数张量列表，每篇长度各不相同；
    vocabulary[id] 给出该 ID 的 Token，metadata 记录来源及各组统计。
    此时每篇包含 BOS 和 EOS，最长 129 项；collate 移位后输入最多 128 项。
    词表大小和训练/生成的词 ID 含义一同保存在模型文件中。
    """
    manifest = prepare_data(directory)
    texts = {}
    for name in ["train", "validation", "test"]:
        records = [json.loads(line) for line in (directory / f"{name}.jsonl").read_text().splitlines()]
        texts[name] = [tokenize(r["text"]) for r in records]
    # 只统计训练集，不能用验证/测试中的词提前决定词表。
    counts = Counter(word for story in texts["train"] for word in story)
    # 有意限制词表：4092 个常用词/标点加四个特殊 Token，控制参数和打分计算量。
    vocabulary = SPECIAL + [word for word, _ in counts.most_common(vocab_limit - len(SPECIAL))]
    to_id = {word: i for i, word in enumerate(vocabulary)}
    encoded, statistics = {}, {}
    for name, stories in texts.items():
        # 字典的 get(word, UNK) 为词表之外的词提供替代 ID，会丢失这些词之间的区别。
        # tensor 的整数 ID 只用于查表；ID 本身不参与梯度更新，Embedding 参数才会更新。
        encoded[name] = [torch.tensor([BOS] + [to_id.get(word, UNK) for word in story] + [EOS])
                         for story in stories]
        unknown = sum(sum(to_id.get(word, UNK) == UNK for word in story) for story in stories)
        tokens = sum(map(len, stories))
        # 每个正文 Token 都是一个目标，每篇还多预测一次 EOS；BOS 不属于预测目标。
        statistics[name] = {"stories": len(stories), "body_tokens": tokens,
                            "targets": tokens + len(stories), "unk_fraction": unknown / tokens}
    return encoded, vocabulary, {"source": manifest, "splits": statistics,
                                  "vocab_size": len(vocabulary),
                                  "example": json.loads((directory / "train.jsonl").read_text().splitlines()[0])["text"]}


def collate(stories):
    """先把每篇故事移位成 X/Y，再补齐本批长度；PAD 不是真实预测目标。

    输入 stories 是 [BOS, 正文..., EOS] 这样的不等长整数张量列表。
    例如 [BOS, lily, ran, ., EOS]：X 为 [BOS, lily, ran, .]，Y 为 [lily, ran, ., EOS]。
    BOS 给首个词提供输入；EOS 是最后一个有效目标。
    返回 X、Y，形状均为 (故事数, 本批最长输入长度)，短故事在右侧补 PAD。
    """
    # story[:-1] 去掉末尾 EOS；story[1:] 去掉开头 BOS，同一列就对应“输入后预测什么”。
    # 必须每篇先移位，再分别补齐 X/Y，避免把 EOS 错放到输入的占位区。
    # batch_first=True 让故事数排在最前面，例如两篇输入长度 7、4，结果均为 (2,7)。
    x = pad_sequence([story[:-1] for story in stories], batch_first=True, padding_value=PAD)
    y = pad_sequence([story[1:] for story in stories], batch_first=True, padding_value=PAD)
    return x, y


def detokenize(tokens):
    """输入 Token 字符串列表，返回适合阅读的文字，不参与预测或训练。

    例如 ['lily', 'ran', '.'] 显示为 'lily ran.'；只整理空格，不纠正模型的内容。
    """
    text = " ".join(tokens)
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    text = re.sub(r"\(\s+", "(", text)
    return re.sub(r"\s+\)", ")", text)


if __name__ == "__main__":
    prepare_data()
