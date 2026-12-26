"""Verify the emitted shader IR, including operands, then probe filter decisions.

Run against the output of generate.cpp. No graphics device or game data is used.
The Windows Direct3D compiler is used only to read synthetic DXBC.
"""
import ctypes as C
from pathlib import Path
import re
import struct
import sys


def disasm(path):
    disassemble = C.WinDLL("d3dcompiler_47.dll", winmode=0x800).D3DDisassemble
    disassemble.argtypes = [C.c_char_p, C.c_size_t, C.c_uint, C.c_char_p, C.POINTER(C.c_void_p)]
    buf = path.read_bytes()
    blob = C.c_void_p()
    status = disassemble(buf, len(buf), 0, None, C.byref(blob))
    if status:
        raise ValueError(f"{path}: DXBC disassembly {status & 0xFFFFFFFF:#x}")
    table = C.cast(blob, C.POINTER(C.POINTER(C.c_void_p)))[0]

    def call(i, result):
        return C.WINFUNCTYPE(result, C.c_void_p)(table[i])(blob)

    try:
        return C.string_at(call(3, C.c_void_p), call(4, C.c_size_t)).decode("ascii", "replace")
    finally:
        call(2, C.c_uint)


def module(path):
    data = path.read_bytes()
    words = struct.unpack(f"<{len(data)//4}I", data)
    assert words[0] == 0x07230203
    i = 5
    while i < len(words):
        op, count = words[i] & 65535, words[i] >> 16
        assert count and i+count <= len(words)
        yield op, words[i+1:i+count]
        i += count


def verify(folder):
    expected = {f"s{dim}{reg}{denorm}{weights}_{filt}"
                for dim in range(4) for reg in range(2) for denorm in range(2)
                for weights in range(2) if not (weights and reg)
                for filt in (0, 1, 4, 5, 15) if not filt or (dim == 2 and not weights)}
    expected.update(f"pcf{delta}_{mode}" for delta in (0, 2, 4) for mode in ("abs", "rel"))
    failures = []
    for name in sorted(expected):
        try:
            check_shader(name, list(module(folder/(name+".spv"))), disasm(folder/(name+".dxbc")))
        except (AssertionError, KeyError, ValueError, IndexError) as ex:
            failures.append((name,str(ex)))
    if failures:
        raise AssertionError(f"{len(failures)} failed: {failures[:12]}")
    print(f"PASS {len(expected)} SPIR-V modules and {len(expected)} DXBC programs")


def check_shader(name, ops, assembly):
    # SPIR-V opcodes. Only index instructions carrying type and result ID.
    typed = {12, 41, 42, 43, 61, 79, 80, 81, 88, 129, 131, 133, 136,
             142, 169, 184, 186, 213, 214, 245}
    defs = {w[1]: (op, w[2:]) for op,w in ops if op in typed}

    def args(value, expected):
        op, inputs = defs[value]
        assert op == expected, f"expected opcode {expected}, found {op}"
        return inputs

    def ids(opcode):
        return [w[1] for op,w in ops if op == opcode]

    if name.startswith("pcf"):
        dim, reg, denorm, weights, filt = 1,0,0,0,15
    else:
        dim, reg, denorm, weights = map(int,name[1:5])
        filt = int(name.split("_")[1])
    if weights:
        assert not ids(88) and "frc " in assembly
        if denorm:
            # The scale multiply and subsequent offset add must share a source.
            mul = re.search(r"mul (r\d+)\.[xy]+, \1\.\w+, l\(3\.000000",assembly)
            assert mul, "scaled coordinate register"
            assert re.search(r"add " + mul[1] + r"\.\w+, " + mul[1] + r"\.\w+, l\(-0\.498535",
                             assembly[mul.end():]), "scaled weight discarded"
        return
    samples = ids(88)
    assert len(samples) == ((4 if not filt else 6) if dim == 2 else 2)
    assert "sample_d" in assembly
    if dim in (0,1) and not reg and not denorm:
        # Derivative inputs must come from pre-offset swizzled UVs.
        dx,dy = args(ids(213)[0],213)[0],args(ids(214)[0],214)[0]
        assert dx == dy
        inputs = args(dx,79 if dim else 81)
        args(inputs[0],61)
        dxbc = re.findall(r"deriv_rt[xy]_coarse r\d+\.\w+, (r\d+)\.", assembly)
        assert len(dxbc)==2 and dxbc[0]==dxbc[1]
        if not name.endswith("_rel"):
            assert dxbc[0]=="r0"
        else:
            writes = [s for s in assembly.split("deriv_rtx_coarse")[0].splitlines()
                      if re.search(r"\w+ "+dxbc[0]+r"\.",s)]
            assert writes and "mov " in writes[-1]
    if dim in (0,1) and reg and denorm:
        assert not re.search(r"div r\d+\.z,",assembly), "unused Z gradient"
    if dim==1 and reg:
        # H and V were initialized in that order. Follow each sample gradient
        # through scale, vector assembly and any unit conversion to its store.
        stores = {w[0]: i for i,(op,w) in enumerate(ops) if op==62}
        sources = []
        for grad in args(samples[0],88)[-2:]:
            coord = args(grad,142)[0]
            x = args(coord,80)[0]
            if denorm:
                x = args(x,136)[0]
            sources.append(stores[args(args(x,81)[0],61)[0]])
        assert sources[0] < sources[1], "reversed gradient registers"
    if dim!=2:
        return
    if filt in (1,4,15):
        assert re.search(r"max r\d+\.w, \|r\d+\.z\|, \|r\d+\.z\|", assembly)
        max_pc = assembly.index("max ")
        select_pc = assembly.index("lt ",max_pc)
        assert ("mul " in assembly[max_pc:select_pc]) == bool(reg and not denorm)
        comparisons = [args(i,186) for i in ids(186) if args(i,186)[1] in ids(43)
                       and args(args(i,186)[1],43)==(0x3f800000,)]
        assert len(comparisons)==1, "must test ordered magnitude > 1"
        magnitude = comparisons[0][0]
        if reg and not denorm:
            magnitude = args(magnitude,133)[0]
        _,kind,h,v = args(magnitude,12)
        assert kind==80 and all(args(axis,12)[1]==4 for axis in (h,v)), "NMax of magnitudes"
    if reg and denorm:
        for gradient in args(samples[0],88)[-2:]:
            coord = args(gradient,142)[0]
            z = args(coord,80)[2]
            _,normalized,raw = args(z,169)
            assert args(normalized,136)[0]==raw and args(raw,81)[1]==2
    if filt:
        # Each signed and unsigned result must be A + (B-A)*f.
        for first,second in zip(samples[2:4],samples[4:]):
            initial, = [idx for idx in ids(245) if args(idx,245)[0]==first]
            diff, = [idx for idx in ids(131) if args(idx,131)==(second,initial)]
            term, = [idx for idx in ids(142) if args(idx,142)[0]==diff]
            assert any(args(idx,129)==(initial,term) for idx in ids(129)), "extrapolated layer"


def transitions():
    f32 = lambda x: struct.unpack("<f",struct.pack("<f",x))[0]
    # Adjacent texels straddling a binary exponent. The old offset-dependent
    # footprint can switch between minification and magnification in one kernel.
    for width in (256,512,1024,2048,4096):
        x = f32(.5 - 4093 * 2**-25)
        y = f32(x + 1/width)
        gradients = []
        for tap in (-1,0,1):
            offset = f32((tap + 1.5/1024) / width)
            gradients.append(f32(f32(y+offset)-f32(x+offset))*width)
        assert min(gradients) <= 1 < max(gradients)
        assert f32(y-x)*width>1
    for a,b in ((0,1), (1,0), (-1,.5), (-.75,-.25)):
        for t in (0,.125,.25,.5,.75,.875):
            out = a+(b-a)*t
            assert out == (1-t)*a+b*t and min(a,b)<=out<=max(a,b)
    for dz in (-8,-1.25,-1,-.5,0,.5,1,1.25,8):
        for layers in (2,4,16):
            expected = abs(dz)>1
            for derivative,scale in ((dz,1),(dz/layers,layers)):
                assert (max(abs(derivative),0)*scale>1)==expected
    print("PASS tap boundaries, signed layer interpolation and normalized layer derivatives")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for the test runner")
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path.cwd())
    transitions()
