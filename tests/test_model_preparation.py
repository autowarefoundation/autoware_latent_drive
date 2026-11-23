"""CPU numerical and fail-closed checks for published-model preparation."""
import importlib.util
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("preparation", ROOT / "scripts/prepare_migraphx_onnx.py")
preparation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preparation)
RNG = np.random.default_rng(7149)


def make_graph(shape, widths, broadcast, extra_output=False, gap=False):
    nodes, initializers = [], []

    def const(name, value, dtype=np.int64):
        initializers.append(numpy_helper.from_array(np.asarray(value, dtype=dtype), name))
        return name

    def emit(name, op, inputs, **attrs):
        nodes.append(helper.make_node(op, inputs, [name], name=name, **attrs))
        return name

    emit("raw", "Transpose", ["x"], perm=list(range(len(shape))))
    last = const("last", [-1])
    step = const("step", [1])
    pair_dims = const("pair_dims", [-1, 2])
    split_sizes = const("split_sizes", [1, 1])
    branches, coefficients = [], []
    start = 0
    for i, width in enumerate(widths):
        p = f"chunk{i}"
        actual_start = start + (2 if gap and i == 1 else 0)
        sl = emit(p + "_slice", "Slice", ["raw", const(p + "_start", [actual_start]), const(p + "_end", [start + width]), last, step])
        shape_name = emit(p + "_shape", "Shape", [sl])
        pairs = emit(p + "_pairs", "Reshape", [sl, pair_dims])
        nodes.append(helper.make_node("Split", [pairs, split_sizes], [p + "_even", p + "_odd"], axis=-1))
        even = emit(p + "_even_sq", "Squeeze", [p + "_even", last])
        odd = emit(p + "_odd_sq", "Squeeze", [p + "_odd", last])
        neg = emit(p + "_neg", "Neg", [odd])
        left = emit(p + "_left", "Unsqueeze", [neg, last])
        right = emit(p + "_right", "Unsqueeze", [even, last])
        cat = emit(p + "_cat", "Concat", [left, right], axis=-1)
        rotation = emit(p + "_rotation", "Reshape", [cat, shape_name])
        coeff_shape = tuple(1 if broadcast else n for n in shape[:-1]) + (width,)
        cosine = RNG.uniform(-1, 1, coeff_shape).astype(np.float32)
        sine = RNG.uniform(-1, 1, coeff_shape).astype(np.float32)
        coefficients.append((cosine, sine))
        first = emit(p + "_first", "Mul", [sl, const(p + "_cos", cosine, np.float32)])
        second = emit(p + "_second", "Mul", [rotation, const(p + "_sin", sine, np.float32)])
        branches.append(emit(p + "_result", "Add", [first, second]))
        start += width
    tail = emit("tail", "Slice", ["raw", const("tail_start", [start]), const("tail_end", [np.iinfo(np.int64).max]), last, step])
    emit("result", "Concat", [*branches, tail], axis=-1)
    outputs = [helper.make_tensor_value_info("result", onnx.TensorProto.FLOAT, shape)]
    if extra_output:
        outputs.append(helper.make_tensor_value_info(branches[0], onnx.TensorProto.FLOAT, [*shape[:-1], widths[0]]))
    model = helper.make_model(helper.make_graph(nodes, "rotary-test", [helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, shape)], outputs, initializers), opset_imports=[helper.make_opsetid("", 18)], ir_version=9)
    onnx.checker.check_model(model)
    return model, coefficients


options = ort.SessionOptions()
options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
cases = [((2, 64), (20, 20, 20)), ((2, 5, 64), (20, 20, 20)), ((2, 3, 5, 64), (20, 20, 20)), ((2, 5, 16), (2, 4, 6))]
with tempfile.TemporaryDirectory(prefix="rotary-cpu-") as tmp:
    tmp = Path(tmp)
    count = 0
    for shape, widths in cases:
        for broadcast in [False, True]:
            for include_tail in ([False, True] if sum(widths) == 60 else [False]):
                model, coefficients = make_graph(shape, widths, broadcast, extra_output=True)
                source, target = tmp / "original.onnx", tmp / "rewritten.onnx"
                onnx.save(model, source)
                rewritten_model = onnx.load(source)
                assert len(preparation.combine_rotary(rewritten_model, include_tail=include_tail)) == 1
                onnx.save(rewritten_model, target)
                x = RNG.normal(size=shape).astype(np.float32)
                x[..., -4:] = np.array([0.0, -0.0, 123.0, -456.0], dtype=np.float32)
                original = ort.InferenceSession(str(source), options, providers=["CPUExecutionProvider"]).run(None, {"x": x})
                rewritten = ort.InferenceSession(str(target), options, providers=["CPUExecutionProvider"]).run(None, {"x": x})
                expected, start = [], 0
                for width, (cosine, sine) in zip(widths, coefficients):
                    chunk = x[..., start:start + width]
                    rotated = np.empty_like(chunk)
                    rotated[..., 0::2] = -chunk[..., 1::2]
                    rotated[..., 1::2] = chunk[..., 0::2]
                    expected.append(chunk * cosine + rotated * sine)
                    start += width
                expected.append(x[..., start:])
                np.testing.assert_array_equal(original[0], np.concatenate(expected, axis=-1))
                for a, b in zip(original, rewritten):
                    np.testing.assert_array_equal(a, b)
                np.testing.assert_array_equal(rewritten[0][..., start:].view(np.uint32), x[..., start:].view(np.uint32))
                count += 1
    model, _ = make_graph((2, 64), (20, 20, 20), True, gap=True)
    onnx.save(model, tmp / "gapped.onnx")
    try:
        preparation.combine_rotary(model)
    except ValueError as error:
        assert "no full rotary patterns matched" in str(error)
    else:
        raise AssertionError("gapped chunks accepted")
    # The public command must reject unknown models before creating output.
    try:
        preparation.prepare(source, tmp / "unqualified.onnx")
    except ValueError as error:
        assert "exact published model hash" in str(error)
    else:
        raise AssertionError("unknown source model accepted")
    assert not (tmp / "unqualified.onnx").exists()
    for recipe in [preparation.TAIL_RECIPE, "unknown-recipe"]:
        try:
            preparation.prepare(source, tmp / "unqualified-tail.onnx", recipe)
        except ValueError:
            pass
        else:
            raise AssertionError("unknown source or recipe accepted")
    assert not (tmp / "unqualified-tail.onnx").exists()
    original_bytes = source.read_bytes()
    try:
        preparation.prepare(source, source)
    except ValueError:
        pass
    else:
        raise AssertionError("source overwrite accepted")
    assert source.read_bytes() == original_bytes

print(f"PASS: {count} CPU cases match independent NumPy and original ONNX exactly; tail bits and external consumers preserved; gapped chunks and unknown sources rejected")
