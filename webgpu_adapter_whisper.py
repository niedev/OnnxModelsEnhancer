"""Batch-one Whisper encoder conversion. Dependencies: onnx and numpy."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T


def _attr(node, key, default=None):
    return next((h.get_attribute_value(a) for a in node.attribute if a.name == key), default)


def _set(node, key, value):
    for attr in node.attribute:
        if attr.name == key:
            attr.i = value
            return
    node.attribute.append(h.make_attribute(key, value))


def _standard(node, op):
    return node.domain in ("", "ai.onnx") and node.op_type == op


def _nbits(node):
    return node.domain == "com.microsoft" and node.op_type == "MatMulNBits"


def _dims(info):
    return tuple(d.dim_value or None for d in info.type.tensor_type.shape.dim)


def _infer(model, fresh):
    # Infer a lightweight copy. Standard MatMul has the same output shape as
    # MatMulNBits with an unpacked [K,N] weight. Never unpack the real weights.
    g = model.graph
    inputs = list(g.input)
    names = {x.name for x in inputs}
    constants, nodes = [], []
    for w in g.initializer:
        if w.name in names:
            continue
        if w.data_type in (T.INT64, T.INT32) and np.prod(w.dims) <= 1024:
            constants.append(w)
        else:
            inputs.append(h.make_tensor_value_info(w.name, w.data_type, w.dims))
    for node in g.node:
        if _nbits(node):
            weight = fresh("virtual_weight")
            inputs.append(h.make_tensor_value_info(
                weight, T.FLOAT, [_attr(node, "K"), _attr(node, "N")]))
            nodes.append(h.make_node("MatMul", [node.input[0], weight], node.output))
        else:
            nodes.append(node)
    shadow = h.make_model(h.make_graph(nodes, "shape_probe", inputs, list(g.output), constants),
                          opset_imports=model.opset_import, ir_version=model.ir_version)
    inferred = onnx.shape_inference.infer_shapes(shadow, data_prop=True).graph
    return {v.name: _dims(v) for v in [*inferred.input, *inferred.value_info, *inferred.output]}


def _reblock(node, weights, fresh):
    # Clone tensor metadata when changing layout so shared inputs stay valid.
    size = _attr(node, "block_size")
    if size == 32:
        return
    k, n = _attr(node, "K"), _attr(node, "N")
    if (_attr(node, "bits", 4) != 4 or not size or size < 32 or size % 32
            or not k or k % size or not n or any(node.input[4:5])):
        raise ValueError(f"{node.name}: block32 requires unpadded packed INT4 without g_idx")
    groups, repeat = k // size, size // 32
    if any(x and x not in weights for x in node.input[1:4]):
        raise ValueError("block32 needs constant weights, scales and optional zero points")
    w, s = (weights[x] for x in node.input[1:3])
    if w.data_type != T.UINT8 or list(w.dims) != [n, groups, size // 2]:
        raise ValueError(f"{node.name}: unexpected packed weight layout")
    scales = nh.to_array(s)
    if scales.size != n * groups:
        raise ValueError(f"{node.name}: invalid scale count")

    def replace(i, array):
        name = fresh("block32")
        weights[name] = nh.from_array(array, name)
        node.input[i] = name

    replace(1, nh.to_array(w).reshape(n, groups * repeat, 16))
    replace(2, np.repeat(scales, repeat))
    if len(node.input) > 3 and node.input[3]:
        z = nh.to_array(weights[node.input[3]])
        if z.dtype == np.uint8:
            packed = z.reshape(n, (groups + 1) // 2)
            unpacked = np.stack([packed & 15, packed >> 4], axis=-1).reshape(n, -1)
            zp = np.repeat(unpacked[:, :groups], repeat, axis=1)
            replace(3, (zp[:, ::2] | (zp[:, 1::2] << 4)).ravel())
        elif z.dtype == scales.dtype and z.size == scales.size:
            replace(3, np.repeat(z, repeat))
        else:
            raise ValueError(f"{node.name}: unsupported zero point layout")
    _set(node, "block_size", 32)


def _attention(a, c, chunks, prefix, opset):
    qs = [f"{prefix}_{i}" for i in range(chunks)]
    options = {"num_outputs": chunks} if opset >= 18 else {}
    yield h.make_node("Split", [a.input[0]], qs, axis=-2, name=prefix+"/split", **options)
    for q in qs:
        yield h.make_node("MatMul", [q, a.input[1]], [q+"s"], name=q+"/scores")
        yield h.make_node("Softmax", [q+"s"], [q+"p"], axis=-1, name=q+"/softmax")
        yield h.make_node("MatMul", [q+"p", c.input[1]], [q+"v"], name=q+"/context")
    yield h.make_node("Concat", [q+"v" for q in qs], c.output, axis=-2, name=prefix+"/join")


def adapt_whisper(source: str | Path, destination: str | Path, *,
                  chunks: int = 3, block32: bool = False,
                  accuracy_level: int | None = None) -> Path:
    """Write a batch-one Whisper encoder and return its path. Never overwrite.

    Accepts single-input, single-output Small, Medium and Turbo encoder exports
    with [batch, mel, frames] -> [batch, time, hidden] and standard ONNX opset 13+.
    chunks=1 skips attention splitting. Otherwise expects direct, unfused
    MatMul -> Softmax(last axis) -> MatMul attention. Use an equal divisor
    of the sequence length. Only proven static reshapes are specialized.
    block32=True reblocks compatible packed 4-bit projections to 32.
    accuracy_level=None preserves individual MatMulNBits attributes, including
    omitted ones. An integer 0..4 explicitly sets all such nodes to that level.
    Reblocking may change numerical results, especially at accuracy level 4.
    """
    source, destination = Path(source), Path(destination)
    if type(chunks) is not int or chunks < 1:
        raise ValueError("chunks must be a positive integer")
    if type(block32) is not bool:
        raise TypeError("block32 must be boolean")
    if accuracy_level is not None and (type(accuracy_level) is not int or accuracy_level not in range(5)):
        raise ValueError("accuracy_level must be None or an integer from 0 to 4")
    if destination.exists():
        raise FileExistsError(destination)
    model = onnx.load(source)
    g = model.graph
    opset = next((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), 0)
    if opset < 13 or len(g.input) != 1 or len(g.output) != 1 or any(
            a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
            for node in g.node for a in node.attribute):
        raise ValueError("Expected a single-input/output flat encoder graph, opset 13+")
    x, y = g.input[0], g.output[0]
    for v in (x, y):
        if len(_dims(v)) != 3 or _dims(v)[0] not in (None, 1):
            raise ValueError("Expected rank-three encoder tensors supporting batch one")
        v.type.tensor_type.shape.dim[0].dim_value = 1
    if _dims(x)[1] not in (80, 128, None) or _dims(y)[2] not in (768, 1024, 1280, None):
        raise ValueError("Expected Whisper Small, Medium or Turbo encoder dimensions")
    del g.value_info[:]
    weights = {v.name: v for v in g.initializer}
    prefix = "__whisper_"
    names = [*weights, x.name, *(s for node in g.node for s in [node.name, *node.output])]
    while any(s.startswith(prefix) for s in names):
        prefix += "_"
    counter = iter(range(10**9))

    def fresh(label):
        return f"{prefix}{label}_{next(counter)}"

    shapes = _infer(model, fresh)
    if chunks > 1 and (not shapes[y.name][1] or shapes[y.name][1] % chunks):
        raise ValueError("Choose chunks dividing the fixed output sequence length, or use chunks=1")
    producers = {s: i for i, node in enumerate(g.node) for s in node.output if s}
    uses = Counter(s for node in g.node for s in node.input)
    uses[y.name] += 1
    replacements, skip = {}, set()
    for i, node in enumerate(g.node):
        if _nbits(node):
            if accuracy_level is not None:
                _set(node, "accuracy_level", accuracy_level)
            if block32:
                _reblock(node, weights, fresh)
        if _standard(node, "Reshape") and node.input[1] not in weights:
            dims = shapes.get(node.output[0])
            if dims and all(dims):
                name = fresh("shape")
                weights[name] = nh.from_array(np.array(dims, np.int64), name)
                node.input[1] = name
        if chunks == 1 or not _standard(node, "MatMul"):
            continue
        j = producers.get(node.input[0])
        if j is None or not _standard(g.node[j], "Softmax"):
            continue
        soft = g.node[j]
        k = producers.get(soft.input[0])
        if k is None or not _standard(g.node[k], "MatMul"):
            continue
        score = g.node[k]
        dims = shapes.get(score.output[0], ())
        axis = _attr(soft, "axis", -1)
        if (uses[soft.output[0]] != 1 or uses[score.output[0]] != 1
                or (axis != -1 and (not dims or axis != len(dims)-1))
                or (dims and (len(dims) < 2 or dims[-2] not in (None, shapes[y.name][1])))):
            raise ValueError("Unsupported attention axes or shared scores. Use chunks=1")
        replacements[i] = list(_attention(score, node, chunks, fresh("attention"), opset))
        skip.update([j, k])
    if chunks > 1 and (not replacements or len(replacements) != sum(
            _standard(n, "Softmax") for n in g.node)):
        raise ValueError("Cannot split every attention block in this export. Use chunks=1")

    # Prune only nodes made unreachable from the output, including old shape code.
    nodes = [n for i, node in enumerate(g.node) if i not in skip
             for n in replacements.get(i, [node])]
    needed, keep = {y.name}, []
    for node in reversed(nodes):
        if needed.intersection(node.output):
            keep.append(node)
            needed.update(s for s in node.input if s)
    del g.node[:]
    g.node.extend(reversed(keep))
    for i in reversed(range(len(g.initializer))):
        if g.initializer[i].name not in needed:
            del g.initializer[i]
    existing = {v.name for v in g.initializer}
    g.initializer.extend(v for name, v in weights.items() if name in needed and name not in existing)
    weights.clear()
    onnx.checker.check_model(model, full_check=True)
    with destination.open("xb") as stream:
        onnx.save(model, stream)
    return destination