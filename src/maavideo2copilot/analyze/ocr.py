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


def _restrict(probs: np.ndarray, chars: list[str], allowed: list[int] | None) -> tuple[np.ndarray, list[str]]:
    """只在空白和 allowed 这些类之间比较时的概率（按行归一化）和对应的字符；allowed 为 None 时原样返回。"""
    if allowed is None:
        return probs, chars
    probs = probs[:, [0, *allowed]]
    return probs / probs.sum(axis=1, keepdims=True), ["", *(chars[i] for i in allowed)]


def _steps(probs: np.ndarray, chars: list[str]) -> list[tuple[str, float, int]]:
    """CTC 贪心解码出的各个字符、各自的把握和出现的第一步，见 decode。"""
    best = probs.argmax(axis=1)
    out = []
    previous = 0
    for step, index in enumerate(best):
        if index != 0 and index != previous and index < len(chars):
            out.append((chars[index], float(probs[step, index]), step))
        previous = index
    return out


def decode(probs: np.ndarray, chars: list[str], allowed: list[int] | None = None) -> Text:
    """CTC 贪心解码。probs 是每一步各类的概率（第 0 类是空白），chars 是各类对应的字符。allowed 给出时，每一步只在
    空白和这些类之间取最大，字符把握用这一步在这些类里归一化后的概率。"""
    steps = _steps(*_restrict(probs, chars, allowed))
    return Text("".join(c for c, _, _ in steps), float(np.mean([s for _, s, _ in steps])) if steps else 0.0)


# 数字前面的负号：只在空白、负号和数字之间比较时至少有这么大的把握。负号只是一条短横，背景纹理、UI 线条也可能读成它。
_MINUS_SCORE = 0.9
# 负号和第一个数字之间最多隔这么多个空白步。识别的每一步约是缩放后画面上 4 个像素（裁图约 4.6 个像素），游戏里负号
# 和数字之间隔约半个字宽；离得更远的短横是背景里的线条。
_MINUS_GAP = 3


def decode_number(probs: np.ndarray, chars: list[str], digits: list[int], minus: int) -> Text:
    """只认数字地解码，数字前面可以有一个负号（例如费用为负时的“-5”）。digits 是各数字的类，minus 是负号的类。
    数字和把握都按只认数字解码（见 decode）；再允许负号解码一次，负号够格时才带上负号。够格的负号：在最前面；不限字符
    时模型在那一步也读成负号（不是“一”这类别的横线）；只在空白、负号和数字之间比较时把握不低于 _MINUS_SCORE；和第一个
    数字之间最多隔 _MINUS_GAP 个空白步。够格的负号后面跟着和只认数字时不同的数字时，读不出符号，按读不出处理（把握
    为 0）；负号不够格时按只认数字的读数。"""
    number = decode(probs, chars, digits)
    restricted, signed_chars = _restrict(probs, chars, [minus, *digits])
    signed = _steps(restricted, signed_chars)
    if len(signed) < 2 or signed[0][0] != chars[minus] or signed[0][1] < _MINUS_SCORE:
        return number
    sign_step, first_digit = signed[0][2], signed[1][2]
    blanks = int((restricted[sign_step:first_digit].argmax(axis=1) == 0).sum())
    if probs[sign_step].argmax() != minus or blanks > _MINUS_GAP:
        return number
    if "".join(c for c, _, _ in signed[1:]) != number.text or not number.text:
        return Text(number.text, 0.0)
    return Text(chars[minus] + number.text, number.score)


class TextRecognizer:
    def __init__(self, model: Path, keys: Path):
        self._session = ort.InferenceSession(str(model), session_options(), providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name
        # 下标 0 是 CTC 的空白，字典之后还有一个空格。
        self._chars = ["", *keys.read_text("utf-8").splitlines(), " "]
        self._digits = [self._chars.index(str(d)) for d in range(10)]
        self._minus = self._chars.index("-")

    def __call__(self, image: np.ndarray, digits: bool = False) -> Text:
        """image 是 BGR 画面中的一块，里面只有一行文字。digits 为真时只认数字和数字前面的负号（见 decode_number）：
        单独一个“0”这样的字形，模型常把把握分给形状相近的字母和符号（“O”“o”“。”），只在数字之间比较时才读得稳。"""
        h, w = image.shape[:2]
        width = max(_HEIGHT, round(w * _HEIGHT / h))
        x = cv2.resize(image, (width, _HEIGHT), interpolation=cv2.INTER_LINEAR)
        x = (cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) / 255 - 0.5) / 0.5
        probs = self._session.run(None, {self._input: x.transpose(2, 0, 1)[None]})[0][0]
        if digits:
            return decode_number(probs, self._chars, self._digits, self._minus)
        return decode(probs, self._chars)
