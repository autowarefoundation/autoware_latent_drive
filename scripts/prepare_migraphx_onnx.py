"""Prepare the exact published ONNX models for MIGraphX rotary fusion.

CPU-only. The original model remains the source of independent references.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


REGISTRY = json.loads((Path(__file__).resolve().parents[1] / "config/model_preparation.json").read_text())
RECIPE = REGISTRY["recipes"]["rotary"]
TAIL_RECIPE = REGISTRY["recipes"]["tail"]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def combine_rotary(model, include_tail=False):
    """Combine adjacent interleaved rotary chunks; preserve arithmetic and tail."""
    producers = {v: n for n in model.graph.node for v in n.output}
    constants = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    for node in model.graph.node:
        if node.op_type == "Constant":
            for attribute in node.attribute:
                if attribute.name == "value":
                    constants[node.output[0]] = numpy_helper.to_array(attribute.t)

    def axis(node):
        return next((a.i for a in node.attribute if a.name == "axis"), None)

    def op(value, kind):
        node = producers.get(value)
        return node if node is not None and node.op_type == kind else None

    def unit_view(value, kind):
        node = op(value, kind)
        return node if node is not None and len(node.input) == 2 and np.array_equal(constants.get(node.input[1]), [-1]) else None

    def rotated(value, raw):
        reshape = op(value, "Reshape")
        if reshape is None:
            return False
        concat = op(reshape.input[0], "Concat")
        if concat is None or axis(concat) != -1 or len(concat.input) != 2:
            return False
        left, right = (unit_view(v, "Unsqueeze") for v in concat.input)
        if left is None or right is None:
            return False
        neg = op(left.input[0], "Neg")
        even = unit_view(right.input[0], "Squeeze")
        odd = unit_view(neg.input[0], "Squeeze") if neg is not None else None
        if odd is None or even is None:
            return False
        split = op(even.input[0], "Split")
        if (split is None or op(odd.input[0], "Split") is not split or axis(split) != -1 or
                len(split.input) != 2 or not np.array_equal(constants.get(split.input[1]), [1, 1]) or
                list(split.output) != [even.input[0], odd.input[0]]):
            return False
        pairs = op(split.input[0], "Reshape")
        return pairs is not None and pairs.input[0] == raw

    def rank(value):
        if value in constants:
            return constants[value].ndim
        node = producers.get(value)
        if node is None:
            return None
        if node.op_type == "Transpose":
            return next((len(a.ints) for a in node.attribute if a.name == "perm"), None)
        if node.op_type == "Gather":
            source, indices = rank(node.input[0]), rank(node.input[1])
            return source - 1 + indices if source is not None and indices is not None else None
        return None

    def slice_range(value):
        node = op(value, "Slice")
        if node is None or len(node.input) not in (4, 5):
            return None
        values = [constants.get(k) for k in node.input[1:]]
        if any(v is None or v.size != 1 for v in values):
            return None
        start, end, ax = [int(v.flat[0]) for v in values[:3]]
        if ax != -1 and (rank(node.input[0]) is None or ax != rank(node.input[0]) - 1):
            return None
        if len(values) == 4 and int(values[3].flat[0]) != 1:
            return None
        return node.input[0], start, end

    def branch(value):
        node = op(value, "Add")
        if node is None:
            return None
        first, second = (op(v, "Mul") for v in node.input)
        if first is None or second is None or len(first.input) != 2 or len(second.input) != 2:
            return None
        raw, cosine = first.input
        rotation, sine = second.input
        sliced = slice_range(raw)
        return (sliced, cosine, sine) if sliced is not None and rotated(rotation, raw) else None

    nodes, changes = [], []
    for node in model.graph.node:
        if node.op_type != "Concat" or axis(node) != -1 or len(node.input) != 4:
            nodes.append(node)
            continue
        branches = [branch(v) for v in node.input[:3]]
        tail = slice_range(node.input[3])
        if any(b is None for b in branches) or tail is None:
            nodes.append(node)
            continue
        ranges = [b[0] for b in branches]
        if (len({b[0] for b in ranges}) != 1 or ranges[0][1] != 0 or
                any(a[2] != b[1] for a, b in zip(ranges, ranges[1:])) or
                tail[0] != ranges[0][0] or tail[1] != ranges[-1][2] or
                any((b[2] - b[1]) % 2 for b in ranges)):
            nodes.append(node)
            continue
        prefix = node.name + "/full_rotary/"

        def literal(name, values, dtype=np.int64):
            name = prefix + name
            if name in producers or name in constants:
                raise ValueError("rotary initializer name collision")
            model.graph.initializer.append(numpy_helper.from_array(np.asarray(values, dtype=dtype), name))
            return name

        def emit(name, kind, inputs, **attributes):
            output = prefix + name
            nodes.append(helper.make_node(kind, inputs, [output], name=output, **attributes))
            return output

        start = literal("start", [0])
        end = literal("end", [ranges[-1][2]])
        last = literal("last_axis", [-1])
        one, two = literal("one", [1]), literal("two", [2])
        zero_axis = literal("zero_axis", [0])
        minus_one = literal("minus_one", [-1])
        pair_dims = literal("pair_dims", [-1, 2])
        mask = literal("mask", [True, False], np.bool_)
        if include_tail and (ranges[-1][2] != 60 or tail[2] != np.iinfo(np.int64).max):
            raise ValueError("tail fusion requires 60 rotary elements followed by four tail elements")
        raw = ranges[0][0] if include_tail else emit("raw", "Slice", [ranges[0][0], start, end, last, one])
        cosine = emit("cosine", "Concat", [b[1] for b in branches], axis=-1)
        sine = emit("sine", "Concat", [b[2] for b in branches], axis=-1)
        if include_tail:
            cosine_shape = emit("cosine_shape", "Shape", [cosine])
            rank_shape = emit("rank_shape", "Shape", [cosine_shape])
            zeros = emit("padding_zeros", "ConstantOfShape", [rank_shape],
                         value=numpy_helper.from_array(np.array([0], dtype=np.int64)))
            end_zeros = emit("padding_end_zeros", "Slice", [zeros, start, minus_one, zero_axis, one])
            four = literal("four", [4])
            padding = emit("padding", "Concat", [zeros, end_zeros, four], axis=0)
            zero = literal("zero", 0, np.float32)
            cosine = emit("padded_cosine", "Pad", [cosine, padding, zero], mode="constant")
            sine = emit("padded_sine", "Pad", [sine, padding, zero], mode="constant")
        shape = emit("shape", "Shape", [raw])
        head = emit("head_shape", "Slice", [shape, start, minus_one, zero_axis, one])
        dims = emit("pair_shape", "Concat", [head, pair_dims], axis=0)
        pairs = emit("pairs", "Reshape", [raw, dims])
        even = emit("even", "Slice", [pairs, start, one, last, one])
        odd = emit("odd", "Slice", [pairs, one, two, last, one])
        negative = emit("negative_odd", "Neg", [odd])
        swapped = emit("swapped", "Where", [mask, negative, even])
        rotation = emit("rotation", "Reshape", [swapped, shape])
        first = emit("first", "Mul", [raw, cosine])
        second = emit("second", "Mul", [rotation, sine])
        rotary = emit("rotary", "Add", [first, second])
        if include_tail:
            selector = literal("tail_selector", [True] * 60 + [False] * 4, np.bool_)
            nodes.append(helper.make_node("Where", [selector, rotary, raw], node.output,
                                          name=node.name + "/full_rotary_tail"))
        else:
            nodes.append(helper.make_node("Concat", [rotary, node.input[3]], node.output,
                                          name=node.name + "/full_rotary", axis=-1))
        changes.append(node.name)

    if not changes:
        raise ValueError("no full rotary patterns matched")
    # Preserve old branches when they have other consumers.
    needed = {v.name for v in model.graph.output}
    live = []
    for node in reversed(nodes):
        if any(v in needed for v in node.output):
            live.append(node)
            needed.update(node.input)
    model.graph.ClearField("node")
    model.graph.node.extend(reversed(live))
    initializers = [i for i in model.graph.initializer if i.name in needed]
    model.graph.ClearField("initializer")
    model.graph.initializer.extend(initializers)
    onnx.checker.check_model(model)
    return changes


def prepare(source, output, recipe=RECIPE):
    source, output = Path(source), Path(output)
    sidecar = Path(str(output) + ".rewrite.json")
    if output.exists() or sidecar.exists() or source.resolve() == output.resolve():
        raise ValueError("use a new output path; original models must remain unchanged")
    source_sha = digest(source)
    if recipe not in (RECIPE, TAIL_RECIPE):
        raise ValueError("unknown preparation recipe")
    entry = next((model for model in REGISTRY["models"].values()
                  if model["source_sha256"] == source_sha), None)
    if entry is None:
        raise ValueError("rotary preparation requires an exact published model hash")
    model = onnx.load(str(source))
    changes = combine_rotary(model, include_tail=recipe == TAIL_RECIPE)
    count = entry["replacement_count"]
    expected_sha = entry["outputs"]["tail" if recipe == TAIL_RECIPE else "rotary"]
    payload = model.SerializeToString()
    output_sha = hashlib.sha256(payload).hexdigest()
    if len(changes) != count or output_sha != expected_sha:
        raise ValueError("prepared model differs from the validated rotary recipe")
    record = {"recipe": recipe, "source": str(source), "source_sha256": source_sha,
              "output_sha256": output_sha, "script_sha256": digest(__file__),
              "replacement_count": count, "arithmetic_order_changed": False}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(payload)
    with sidecar.open("x") as stream:
        stream.write(json.dumps(record, indent=2) + "\n")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--recipe", choices=[RECIPE, TAIL_RECIPE], default=RECIPE)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.output, args.recipe), indent=2))
