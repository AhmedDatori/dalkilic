#!/usr/bin/env python3
"""Export the final crack classifier to ONNX for the in-browser demo, then make smaller copies of it.

The model is loaded exactly as the reference predict.py loads it (its CrackNet class and model.safetensors, float32).
Backbone and both heads are wrapped into one module: it takes pixels in [0, 1], shape (N, 3, 224, 224) (normalisation
with the ImageNet mean and std happens inside, as in predict.py), and returns two softmax vectors:
element (Wall, Beam, Slab, Column) and damage level (Low, Medium, High).

    python tools/export_onnx.py --model-dir /path/to/clean_cv_v1_dinov3_vits_distilled_final --out WORK_DIR

Writes into WORK_DIR:
    crack_fp32.onnx      the plain export: float32 weights, float32 maths
    crack_fp16w.onnx     float16 storage for the weights of every MatMul / Gemm / Conv, cast back to float32 when the
                         model is loaded: float32 maths, half the file
    crack_int8w.onnx     int8 storage for the same weights (symmetric, one scale per output channel), turned back
                         into float32 by DequantizeLinear: float32 maths, a quarter of the file
    crack_int8bB.onnx    int8 storage with one float16 scale per block of B input weights (B = 16, 32, 64) for the
                         MatMul weights, rebuilt by Cast/Mul/Reshape (folded at load): float32 maths; Conv and heads fp16
    crack_int8dyn.onnx   onnxruntime's dynamic quantisation (int8 weights AND int8 activations), for comparison
    export.json          versions, sizes, node counts, and a quick PyTorch-vs-ONNX check on random inputs

Copy the chosen file to site/model/ (see README.md). Runs on a CPU in about a minute; no GPU needed.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper

WEIGHT_OPS = {'MatMul': 1, 'Gemm': 1, 'Conv': 1}      # op type -> index of its weight input


def load_reference(model_dir: Path):
    """Import predict.py from the model folder and load the network exactly as it does."""
    spec = importlib.util.spec_from_file_location('crack_predict', model_dir / 'predict.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    net, cfg = mod.load_model(model_dir, 'cpu')
    return mod, net, cfg


class DemoNet(torch.nn.Module):
    """pixels in [0, 1] (N, 3, S, S) -> (element probabilities (N, 4), damage probabilities (N, 3))."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, pixels):
        le, ld = self.net(pixels)
        return torch.softmax(le, dim=1), torch.softmax(ld, dim=1)


def export_fp32(net, size, path: Path, opset: int):
    wrapper = DemoNet(net).eval()
    x = torch.rand(2, 3, size, size)
    kw = dict(input_names=['pixels'], output_names=['element', 'damage'], opset_version=opset)
    try:        # the TorchScript exporter: mature for ViTs, folds constants (RoPE tables) by itself
        torch.onnx.export(wrapper, (x,), str(path), dynamo=False, do_constant_folding=True,
                          dynamic_axes={'pixels': {0: 'batch'}, 'element': {0: 'batch'}, 'damage': {0: 'batch'}}, **kw)
        how = 'torchscript'
    except Exception as e:                                                   # newer torch without it
        print('TorchScript exporter failed, using the dynamo exporter:', repr(e)[:200])
        batch = torch.export.Dim('batch', min=1, max=64)
        prog = torch.onnx.export(wrapper, (x,), dynamo=True, dynamic_shapes=({0: batch},), **kw)
        prog.optimize()
        prog.save(str(path))
        how = 'dynamo'
    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    return how


def weight_inputs(model):
    """(node, input index, initializer) for every MatMul / Gemm / Conv whose weight is a stored tensor."""
    inits = {i.name: i for i in model.graph.initializer}
    out = []
    for node in model.graph.node:
        k = WEIGHT_OPS.get(node.op_type)
        if k is not None and len(node.input) > k and node.input[k] in inits:
            out.append((node, k, inits[node.input[k]]))
    return out


def replace_weights(model, make):
    """For each weight tensor, `make(node, array)` returns (new initializers, a node that rebuilds the float32 weight
    under its old name). Shared weights are converted once."""
    g = model.graph
    done, new_nodes = set(), []
    for node, _, init in weight_inputs(model):
        if init.name in done:
            continue
        done.add(init.name)
        arr = numpy_helper.to_array(init)
        if arr.dtype != np.float32:
            continue
        inits, rebuild = make(node, init.name, arr)
        g.initializer.remove(init)
        g.initializer.extend(inits)
        new_nodes.extend(rebuild if isinstance(rebuild, list) else [rebuild])
    nodes = list(g.node)
    del g.node[:]
    g.node.extend(new_nodes + nodes)            # rebuilt weights first: the graph stays topologically sorted
    return len(done)


def to_fp16_weights(model):
    def make(node, name, arr):
        half = numpy_helper.from_array(arr.astype(np.float16), name + '__fp16')
        return [half], helper.make_node('Cast', [half.name], [name], to=TensorProto.FLOAT, name=name + '__cast')
    return replace_weights(model, make)


def channel_axis(node, arr):
    """Axis of the output channels of a weight: one scale per output channel."""
    if node.op_type == 'Conv':
        return 0
    if node.op_type == 'Gemm':
        trans_b = next((a.i for a in node.attribute if a.name == 'transB'), 0)
        return 0 if trans_b else 1
    return arr.ndim - 1                              # MatMul: x @ W, W is (in, out)


def to_int8_weights(model):
    def make(node, name, arr):
        axis = channel_axis(node, arr)
        red = tuple(i for i in range(arr.ndim) if i != axis)
        amax = np.abs(arr).max(axis=red)
        scale = np.where(amax > 0, amax / 127.0, 1.0).astype(np.float32)
        shape = [1] * arr.ndim
        shape[axis] = -1
        q = np.clip(np.rint(arr / scale.reshape(shape)), -127, 127).astype(np.int8)
        qi = numpy_helper.from_array(q, name + '__q')
        si = numpy_helper.from_array(scale, name + '__scale')
        zi = numpy_helper.from_array(np.zeros_like(scale, dtype=np.int8), name + '__zero')
        dq = helper.make_node('DequantizeLinear', [qi.name, si.name, zi.name], [name], axis=axis, name=name + '__dq')
        return [qi, si, zi], dq
    return replace_weights(model, make)


def to_int8_block_weights(model, block=32):
    """int8 storage with one scale per block of `block` consecutive input weights (instead of one per output channel),
    for the MatMul weights (98% of the parameters). Rebuilt with plain Cast, Mul and Reshape, which onnxruntime folds
    into float32 weights once when the model is loaded: float32 maths, no special operators. Scales are stored as
    float16. The patch-embedding Conv and the two small heads (Gemm) keep float16 weights."""
    def make(node, name, arr):
        if node.op_type != 'MatMul' or arr.shape[0] % block:
            half = numpy_helper.from_array(arr.astype(np.float16), name + '__fp16')
            return [half], helper.make_node('Cast', [half.name], [name], to=TensorProto.FLOAT, name=name + '__cast')
        k, n = arr.shape                                   # x @ W, W is (in, out): blocks run along the input axis
        blocks = arr.reshape(k // block, block, n)
        amax = np.abs(blocks).max(axis=1, keepdims=True)
        scale16 = np.where(amax > 0, amax / 127.0, 1.0).astype(np.float16)
        q = np.clip(np.rint(blocks / scale16.astype(np.float32)), -127, 127).astype(np.int8)
        qi = numpy_helper.from_array(q, name + '__q')
        si = numpy_helper.from_array(scale16, name + '__scale')
        shape = numpy_helper.from_array(np.array([k, n], np.int64), name + '__shape')
        nodes = [helper.make_node('Cast', [qi.name], [name + '__qf'], to=TensorProto.FLOAT, name=name + '__castq'),
                 helper.make_node('Cast', [si.name], [name + '__sf'], to=TensorProto.FLOAT, name=name + '__casts'),
                 helper.make_node('Mul', [name + '__qf', name + '__sf'], [name + '__w'], name=name + '__mul'),
                 helper.make_node('Reshape', [name + '__w', shape.name], [name], name=name + '__reshape')]
        return [qi, si, shape], nodes
    return replace_weights(model, make)


def quick_check(net, size, paths, threads=4):
    """PyTorch vs ONNX Runtime on random inputs: largest probability difference per file."""
    import onnxruntime as ort
    torch.manual_seed(0)
    x = torch.rand(4, size, size, 3).permute(0, 3, 1, 2).contiguous()
    with torch.inference_mode():
        pe, pd = DemoNet(net).eval()(x)
    res = {}
    for p in paths:
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        s = ort.InferenceSession(str(p), so, providers=['CPUExecutionProvider'])
        oe, od = s.run(None, {'pixels': x.numpy()})
        res[p.name] = dict(max_abs_element=float(np.abs(oe - pe.numpy()).max()),
                           max_abs_damage=float(np.abs(od - pd.numpy()).max()))
    return res


def sha256(p: Path):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--model-dir', required=True, type=Path, help='folder with predict.py, config.json, model.safetensors')
    ap.add_argument('--out', required=True, type=Path, help='folder for the ONNX files')
    ap.add_argument('--opset', type=int, default=17)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--blocks', type=int, nargs='*', default=[16, 32, 64], help='block sizes of the block-int8 copies')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    a.out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    ref, net, cfg = load_reference(a.model_dir)
    size = int(cfg['input_size'])
    fp32 = a.out / 'crack_fp32.onnx'
    how = export_fp32(net, size, fp32, a.opset)
    print(f'exported {fp32} ({how}) in {time.time() - t0:.0f} s')

    base = onnx.load(str(fp32))
    m16 = onnx.load(str(fp32))
    n16 = to_fp16_weights(m16)
    onnx.checker.check_model(m16)
    onnx.save(m16, str(a.out / 'crack_fp16w.onnx'))
    m8 = onnx.load(str(fp32))
    n8 = to_int8_weights(m8)
    onnx.checker.check_model(m8)
    onnx.save(m8, str(a.out / 'crack_int8w.onnx'))
    print(f'weights converted: fp16 {n16}, int8 {n8}')
    blocked = []
    for b in a.blocks:
        mb = onnx.load(str(fp32))
        to_int8_block_weights(mb, b)
        onnx.checker.check_model(mb)
        blocked.append(a.out / f'crack_int8b{b}.onnx')
        onnx.save(mb, str(blocked[-1]))

    dyn = a.out / 'crack_int8dyn.onnx'
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantize_dynamic(str(fp32), str(dyn), weight_type=QuantType.QInt8, per_channel=True,
                         op_types_to_quantize=['MatMul', 'Gemm'])
    except Exception as e:
        print('dynamic quantisation failed:', repr(e)[:300])

    files = [p for p in (fp32, a.out / 'crack_fp16w.onnx', a.out / 'crack_int8w.onnx', *blocked, dyn) if p.exists()]
    check = quick_check(net, size, files, a.threads)
    ops = {}
    for n in base.graph.node:
        ops[n.op_type] = ops.get(n.op_type, 0) + 1
    info = dict(
        model=cfg['name'], timm_model=cfg['timm_model'], params=int(sum(p.numel() for p in net.parameters())),
        exporter=how, opset=a.opset, torch=torch.__version__, onnx=onnx.__version__,
        onnxruntime=__import__('onnxruntime').__version__, timm=__import__('timm').__version__,
        source_sha256=sha256(a.model_dir / 'model.safetensors'),
        inputs='pixels: float32 (N, 3, %d, %d), values in [0, 1], RGB; normalisation is inside the graph' % (size, size),
        outputs=dict(element=cfg['elements'], damage=cfg['levels']),
        fp32_ops=dict(sorted(ops.items(), key=lambda kv: -kv[1])), weights_converted=dict(fp16=n16, int8=n8),
        files={p.name: dict(bytes=p.stat().st_size, mb=round(p.stat().st_size / 1e6, 1), sha256=sha256(p)) for p in files},
        random_input_check=check)
    (a.out / 'export.json').write_text(json.dumps(info, indent=1))
    print(json.dumps(dict(files=info['files'], random_input_check=check), indent=1))


if __name__ == '__main__':
    sys.exit(main())
