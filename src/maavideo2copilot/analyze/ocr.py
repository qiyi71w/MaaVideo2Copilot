"""文字识别：PaddleOCR 的识别模型（ONNX），读取一块只含一行文字的画面。"""

import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

_HEIGHT = 48


def session_options() -> ort.SessionOptions:
    """输入都很小，线程多了反而在线程调度上空转，限制在 4 个以内。"""
    options = ort.SessionOptions()
    options.intra_op_num_threads = min(4, os.cpu_count() or 1)
    options.inter_op_num_threads = 1
    return options


@dataclass(frozen=True)
class Text:
    text: str
    score: float  # 各字符置信度的平均值；没有字符时为 0


def decode(probs: np.ndarray, chars: list[str], allowed: list[int] | None = None) -> Text:
    """CTC 贪心解码。probs 是每一步各类的概率（第 0 类是空白），chars 是各类对应的字符。allowed 给出时，每一步只在
    空白和这些类之间取最大，字符把握用这一步在这些类里归一化后的概率。"""
    if allowed is not None:
        probs = probs[:, [0, *allowed]]
        probs = probs / probs.sum(axis=1, keepdims=True)
        chars = ["", *(chars[i] for i in allowed)]
    best = probs.argmax(axis=1)
    out, scores = [], []
    previous = 0
    for step, index in enumerate(best):
        if index != 0 and index != previous and index < len(chars):
            out.append(chars[index])
            scores.append(float(probs[step, index]))
        previous = index
    return Text("".join(out), float(np.mean(scores)) if scores else 0.0)


class TextRecognizer:
    def __init__(self, model: Path, keys: Path):
        self._session = ort.InferenceSession(str(model), session_options(), providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name
        # 下标 0 是 CTC 的空白，字典之后还有一个空格。
        self._chars = ["", *keys.read_text("utf-8").splitlines(), " "]
        self._digits = [self._chars.index(str(d)) for d in range(10)]

    def __call__(self, image: np.ndarray, digits: bool = False) -> Text:
        """image 是 BGR 画面中的一块，里面只有一行文字。digits 为真时只认数字：单独一个“0”这样的字形，
        模型常把把握分给形状相近的字母和符号（“O”“o”“。”），只在数字之间比较时才读得稳。"""
        h, w = image.shape[:2]
        width = max(_HEIGHT, round(w * _HEIGHT / h))
        x = cv2.resize(image, (width, _HEIGHT), interpolation=cv2.INTER_LINEAR)
        x = (cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) / 255 - 0.5) / 0.5
        probs = self._session.run(None, {self._input: x.transpose(2, 0, 1)[None]})[0][0]
        return decode(probs, self._chars, self._digits if digits else None)
