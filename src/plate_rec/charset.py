"""车牌字符集与标签编解码。

CCPD 的文件名使用三组索引编码车牌：
    省份索引(0-30) _ 字母索引(0-25) _ 字母/数字索引(0-35)

本模块把这些索引转换成人类可读的字符串，并提供训练用的统一字符表。
统一字符表有意去掉了容易与数字混淆的 I / O（中国车牌不使用这两个字母），
因此模型的类别数为 len(CHARS) + 1（0 号留给 CTC blank）。
"""
from __future__ import annotations

import re
from typing import Iterable

# CCPD 原始索引表（顺序不能改）
CCPD_PROVINCES = [
    "皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑",
    "苏", "浙", "京", "闽", "赣", "鲁", "豫", "鄂", "湘", "粤",
    "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁", "新",
]
CCPD_ALPHABETS = list("ABCDEFGHJKLMNPQRSTUVWXYZIO")
CCPD_ADS = list("ABCDEFGHJKLMNPQRSTUVWXYZ") + list("0123456789") + ["I", "O"]

# 训练/推理统一字符表：31 省 + 24 字母 + 10 数字 = 65
PROVINCES = "".join(CCPD_PROVINCES)
LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"
DIGITS = "0123456789"
CHARS = PROVINCES + LETTERS + DIGITS
CHAR_TO_INDEX = {c: i + 1 for i, c in enumerate(CHARS)}  # 0 = CTC blank
INDEX_TO_CHAR = {i + 1: c for i, c in enumerate(CHARS)}
NUM_CLASSES = len(CHARS) + 1
BLANK_INDEX = 0

PROVINCE_SET = set(PROVINCES)
PLATE_RE = re.compile(r"^[\u4e00-\u9fa5][A-Z][A-Z0-9]{5,6}$")


def _ads_char(index: int) -> str:
    ch = CCPD_ADS[index]
    # 中国车牌不使用 I/O；出现时归一到 1/0，避免模型学习两个等价类别
    return {"I": "1", "O": "0"}.get(ch, ch)


def decode_ccpd_indices(indices: Iterable[int]) -> str:
    """把 CCPD 的 7 个索引解码成车牌字符串。"""
    idx = [int(i) for i in indices]
    if len(idx) not in (7, 8):
        raise ValueError(f"CCPD 标签长度应为 7 或 8，实际 {len(idx)}")
    out = [CCPD_PROVINCES[idx[0]], CCPD_ALPHABETS[idx[1]]]
    out.extend(_ads_char(i) for i in idx[2:])
    return "".join(out)


def normalize_plate(text: str) -> str:
    """清理用户输入/文件名中的车牌号。"""
    text = (text or "").strip().upper()
    text = re.sub(r"[\s\-_.·•]", "", text)
    # 去掉常见的“车牌”“号牌”等前后缀
    for prefix in ("车牌号", "车牌", "号牌"):
        if text.startswith(prefix):
            text = text[len(prefix):]
    # 只在非省份位置替换 I/O
    if text:
        head, tail = text[0], text[1:]
        tail = tail.replace("I", "1").replace("O", "0")
        text = head + tail
    return text


def is_valid_plate(text: str) -> bool:
    return bool(PLATE_RE.match(text or ""))


def text_to_indices(text: str) -> list[int]:
    """字符串 -> CTC 目标索引（不含 blank）。"""
    text = normalize_plate(text)
    out = []
    for ch in text:
        if ch not in CHAR_TO_INDEX:
            raise ValueError(f"字符 {ch!r} 不在字符表中")
        out.append(CHAR_TO_INDEX[ch])
    return out


def indices_to_text(indices: Iterable[int]) -> str:
    return "".join(INDEX_TO_CHAR.get(int(i), "") for i in indices)


def ctc_greedy_decode(logits, blank: int = BLANK_INDEX) -> tuple[str, float]:
    """CTC 贪心解码。

    Args:
        logits: (T, C) 的 numpy 数组或 torch 张量（已 softmax 或未 softmax 均可）
        blank: blank 类别索引
    Returns:
        (文本, 平均字符置信度)
    """
    import numpy as np

    if hasattr(logits, "detach"):
        logits = logits.detach().cpu().numpy()
    logits = np.asarray(logits)
    if logits.ndim == 1:
        logits = logits[None, :]
    # 模型输出 log_softmax；转成概率用于置信度展示
    if float(logits.min()) < 0:
        logits = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs = probs / np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)
    else:
        probs = logits / np.maximum(logits.sum(axis=1, keepdims=True), 1e-12)
    best = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    collapsed: list[int] = []
    confs: list[float] = []
    prev = -1
    for t, idx in enumerate(best.tolist()):
        if idx != blank and idx != prev:
            collapsed.append(idx)
            confs.append(float(conf[t]))
        prev = idx
    text = indices_to_text(collapsed)
    mean_conf = float(np.mean(confs)) if confs else 0.0
    return text, mean_conf


def ctc_prefix_beam_search(
    logits,
    blank: int = BLANK_INDEX,
    beam_width: int = 16,
    prefer_len: int | None = None,
) -> tuple[str, float]:
    """CTC 前缀 beam search，可约束输出长度。

    用于绿牌等固定 8 位场景，缓解贪心解码漏掉窄字符（如数字 1）的问题。
    """
    import numpy as np

    if hasattr(logits, "detach"):
        logits = logits.detach().cpu().numpy()
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim == 1:
        logits = logits[None, :]
    # log_softmax -> 概率
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = probs / np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)
    logp = np.log(np.maximum(probs, 1e-12))
    T, C = logp.shape
    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, -np.inf)}
    for t in range(T):
        new: dict[tuple[int, ...], tuple[float, float]] = {}
        for prefix, (p_b, p_nb) in beams.items():
            p_total = np.logaddexp(p_b, p_nb)
            # blank：前缀不变
            nb = new.get(prefix, (-np.inf, -np.inf))
            new[prefix] = (np.logaddexp(nb[0], p_total + logp[t, blank]), nb[1])
            # 非 blank
            for c in range(C):
                if c == blank:
                    continue
                lp = logp[t, c]
                if prefix and c == prefix[-1]:
                    # 重复字符：只有“上一个状态是 blank”才能扩展
                    key = prefix + (c,)
                    old = new.get(key, (-np.inf, -np.inf))
                    new[key] = (old[0], np.logaddexp(old[1], p_b + lp))
                    # 不扩展，保持在原前缀
                    old2 = new.get(prefix, (-np.inf, -np.inf))
                    new[prefix] = (old2[0], np.logaddexp(old2[1], p_nb + lp))
                else:
                    key = prefix + (c,)
                    old = new.get(key, (-np.inf, -np.inf))
                    new[key] = (old[0], np.logaddexp(old[1], p_total + lp))
        # 剪枝
        items = sorted(new.items(), key=lambda kv: np.logaddexp(kv[1][0], kv[1][1]), reverse=True)
        beams = dict(items[:beam_width])

    candidates = [(p, np.logaddexp(pb, pnb)) for p, (pb, pnb) in beams.items()]
    if not candidates:
        return "", 0.0
    if prefer_len is not None:
        preferred = [c for c in candidates if len(c[0]) == prefer_len]
        if preferred:
            candidates = preferred
    prefix, score = max(candidates, key=lambda c: c[1])
    text = indices_to_text(prefix)
    conf = float(np.exp(score / max(1, len(prefix))))
    return text, conf


def format_plate(text: str, color: str | None = None) -> str:
    """用于界面展示：省份与字母后加分隔，如 皖A·D13727。"""
    text = normalize_plate(text)
    if len(text) >= 2:
        return f"{text[0]}{text[1]}·{text[2:]}"
    return text
