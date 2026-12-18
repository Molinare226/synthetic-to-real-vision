"""Adapt the official English CRNN CTC head to digits and a decimal point.

The English model uses CTC blank at 0, digits 0-9 at 1-10, then letters.
Our dictionary keeps these first 11 classes and adds '.' at class 11.
Only the new dot column is initialized; all other weights are copied.
"""
import argparse
from pathlib import Path

import paddle


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True, help="Official .pdparams")
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()
    paddle.set_device("cpu")
    paddle.seed(20261216)
    state = paddle.load(str(args.source))
    weight = state["head.fc.weight"]
    bias = state["head.fc.bias"]
    if tuple(weight.shape) != (192, 37) or tuple(bias.shape) != (37,):
        raise ValueError("Expected the official English CRNN head with 37 CTC classes")
    # The dot class starts near a typical digit class and learns from our data.
    digits = weight[:, 1:11]
    dot_weight = digits.mean(axis=1, keepdim=True) + 0.01 * paddle.randn([192, 1])
    dot_bias = bias[1:11].mean().reshape([1])
    state["head.fc.weight"] = paddle.concat([weight[:, :11], dot_weight], axis=1)
    state["head.fc.bias"] = paddle.concat([bias[:11], dot_bias], axis=0)
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    output = args.output_prefix.with_suffix(".pdparams")
    paddle.save(state, str(output))
    print(f"Saved {output} with CTC classes: blank, 0-9, dot")


if __name__ == "__main__":
    main()
