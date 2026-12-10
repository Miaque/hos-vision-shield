"""Replay unchanged Gen1 backbone kernels; dynamic proposals and NMS stay eager."""
from weakref import WeakValueDictionary

import torch


_owners = WeakValueDictionary()
_library = torch.library.Library('vision_shield_plate', 'DEF')
_library.define('backbone(Tensor pixels, int owner) -> (Tensor, Tensor, Tensor, Tensor, Tensor)')
_library.impl('backbone', lambda pixels, owner: _owners[owner].replay(pixels), 'CUDA')

# Local plate confirms resize their crop to a 320-pixel long side (quality.py local confirm, redaction.py local
# recheck) and Gen1 pads both sides to multiples of 32, so the backbone only ever sees these 19 local shapes.
# They are captured once at load; before this, every local shape after the second one ran the eager backbone
# (~1460 kernels, about 11 ms of host time per call).
LOCAL_SHAPES = frozenset({(1, 3, 320, 32 * k) for k in range(1, 11)} | {(1, 3, 32 * k, 320) for k in range(1, 10)})
MAX_OTHER_SHAPES = 2


def admits(shape, cached_shapes):
    """Local shapes are always graphed; at most MAX_OTHER_SHAPES other shapes (full frames) are, the rest stay eager."""
    return shape in LOCAL_SHAPES or sum(other not in LOCAL_SHAPES for other in cached_shapes) < MAX_OTHER_SHAPES


def replace_backbone(graph, owner):
    calls = [node for node in graph.nodes() if node.kind() == 'prim::CallMethod'
             and node.inputsAt(0).node().kind() == 'prim::GetAttr'
             and node.inputsAt(0).node().s('name') == 'backbone']
    if len(calls) != 1:
        raise RuntimeError('Unexpected Gen1 backbone graph')
    call = calls[0]
    with graph.insert_point_guard(call):
        key = graph.insertConstant(owner)
    node = graph.create('vision_shield_plate::backbone', [call.inputsAt(1), key], 5)
    node.insertBefore(call)
    packed = graph.create('prim::TupleConstruct', list(node.outputs()), 1)
    packed.output().setType(call.output().type())
    packed.insertBefore(call)
    call.output().replaceAllUsesWith(packed.output())
    call.destroy()
    torch._C._jit_pass_inline(graph)
    graph.lint()
    return graph


class GraphedPlate:
    def __init__(self, model):
        from vision_shield.detection.egoblur import _async_device_moves

        self.model, self.backbone = model.model, model.model.model.backbone
        self.cache = {}
        self.pool = None  # one memory pool shared by all captured graphs (created at the first capture)
        self.stats = dict(replays=0, captures=0, eager=0)
        _owners[id(self)] = self
        # shortcut: fixed Gen1 wrapper; graph guards must be reviewed when changing model exports.
        graph = replace_backbone(self.model.forward.graph.copy(), id(self))
        self.forward = _async_device_moves(model, graph=graph)

    def __call__(self, pixels):
        return self.forward(self.model, pixels)

    def replay(self, pixels):
        key = (tuple(pixels.shape), pixels.dtype, pixels.device)
        if key not in self.cache:
            # Local shapes and up to two full-frame shapes are graphed; other shapes keep the exact eager path.
            if not admits(key[0], [cached[0] for cached in self.cache]):
                self.stats['eager'] += 1
                return self.backbone(pixels)
            self.stats['captures'] += 1
            static = torch.empty_like(pixels)
            static.copy_(pixels)
            stream = torch.cuda.Stream(device=pixels.device)
            stream.wait_stream(torch.cuda.current_stream(pixels.device))
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.backbone(static)
            torch.cuda.current_stream(pixels.device).wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            if self.pool is None:
                self.pool = torch.cuda.graph_pool_handle()
            # Shared pool: one graph's replay may reuse another graph's output memory. Safe because every replay
            # below clones its outputs immediately, and Gen1 runs on the single detection thread only.
            with torch.cuda.graph(graph, pool=self.pool, capture_error_mode='thread_local'):
                output = self.backbone(static)
            self.cache[key] = static, graph, output
        static, graph, output = self.cache[key]
        self.stats['replays'] += 1
        static.copy_(pixels)
        graph.replay()
        # Fresh outputs prevent a later replay or downstream in-place work from changing older results.
        return tuple(value.clone() for value in output)
