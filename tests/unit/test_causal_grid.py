"""Unit tests verifying strict prefix causality of the DualGate v2 checkpoint grid."""
from __future__ import annotations

import random

from state_inference.thinking.causal_grid import (
    detect_causal_reflection_positions,
    select_causal_checkpoint_positions,
)


def test_causal_grid_prefix_invariance():
    for stride in (128, 256, 512):
        for l1 in (0, 100, 255, 256, 512, 1024, 2048, 4096):
            short_grid = select_causal_checkpoint_positions(l1, stride=stride)
            for l2 in (l1, l1 + 17, l1 + 512, 8192):
                if l2 < l1:
                    continue
                long_grid = select_causal_checkpoint_positions(l2, stride=stride)
                assert short_grid == [p for p in long_grid if p <= l1]


def test_causal_reflection_detector_suffix_invariance():
    vocab = ["step", "solve", "x=1", "wait", "let me double-check", "alternatively", "done", "hold on", "foo"]
    rng = random.Random(42)
    decode_fn = lambda ids: " ".join(vocab[i] for i in ids)

    prefix = [rng.randrange(len(vocab)) for _ in range(700)]
    suffix_a = [0] * 1000
    suffix_b = [3, 4, 5, 7] * 500

    hits_prefix = detect_causal_reflection_positions(prefix, decode_fn, min_pos=256, min_spacing=128, scan_step=32)
    hits_a = detect_causal_reflection_positions(prefix + suffix_a, decode_fn, min_pos=256, min_spacing=128, scan_step=32)
    hits_b = detect_causal_reflection_positions(prefix + suffix_b, decode_fn, min_pos=256, min_spacing=128, scan_step=32)

    cutoff = (len(prefix) // 32) * 32
    assert hits_prefix == [p for p in hits_a if p <= cutoff]
    assert hits_prefix == [p for p in hits_b if p <= cutoff]
    for a, b in zip(hits_a, hits_a[1:]):
        assert b - a >= 128


def test_qwen35_xml_tool_call_parser():
    import re, json

    sample = (
        "<tool_call>\n"
        "<function=mv>\n"
        "<parameter=source>final_report.pdf</parameter>\n"
        "<parameter=destination>temp</parameter>\n"
        "</function>\n"
        "</tool_call>\n"
        "<tool_call>\n"
        "<function=ls>\n"
        "<parameter=a>true</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    blocks = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", sample, flags=re.DOTALL)
    assert len(blocks) == 2
    m0 = re.search(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", blocks[0], flags=re.DOTALL)
    assert m0 is not None and m0.group(1) == "mv"
    params0 = dict(re.findall(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", m0.group(2), flags=re.DOTALL))
    assert params0 == {"source": "final_report.pdf", "destination": "temp"}
    m1 = re.search(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", blocks[1], flags=re.DOTALL)
    assert m1 is not None and m1.group(1) == "ls"
    params1 = dict(re.findall(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", m1.group(2), flags=re.DOTALL))
    assert params1 == {"a": "true"}

