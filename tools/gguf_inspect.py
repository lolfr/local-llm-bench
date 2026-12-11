#!/usr/bin/env python3
"""Print a GGUF header: general.* metadata and a histogram of tensor types.

  python3 tools/gguf_inspect.py model.gguf [...]

Why: when a model is slow, check WHAT the runtime is actually loading before
blaming kernels. A tensor type id outside upstream ggml's enum is a custom type
of a llama.cpp fork (it needs that fork's kernels). This is how the 27B's
6 s/command was attributed to memory bandwidth and not to a generic fallback:
both models used the same custom packed type, same binary, same efficiency.
Reads only the header; stdlib only.
"""
import struct
import sys

UPSTREAM = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1",
            10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS",
            17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S",
            23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
            30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4"}
SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def rd(f, fmt):
    return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]


def rstr(f):
    return f.read(rd(f, "Q")).decode("utf-8", "replace")


def rval(f, t):
    if t == 8:
        return rstr(f)
    if t == 9:
        et, n = rd(f, "I"), rd(f, "Q")
        vals = [rval(f, et) for _ in range(n)]
        return vals if n <= 8 else f"[{n} items]"
    return rd(f, SCALAR[t])


def inspect(path: str) -> dict:
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        ver, nt, nkv = rd(f, "I"), rd(f, "Q"), rd(f, "Q")
        meta = {}
        for _ in range(nkv):
            k = rstr(f)
            t = rd(f, "I")
            v = rval(f, t)
            if k.startswith("general.") or "quant" in k.lower():
                meta[k] = v
        hist: dict[int, int] = {}
        for _ in range(nt):
            rstr(f)
            nd = rd(f, "I")
            for _ in range(nd):
                rd(f, "Q")
            ty = rd(f, "I")
            rd(f, "Q")
            hist[ty] = hist.get(ty, 0) + 1
    return {"version": ver, "tensors": nt, "meta": meta, "types": hist}


def main(paths):
    for path in paths:
        info = inspect(path)
        print(f"## {path.split('/')[-1]} - gguf v{info['version']}, {info['tensors']} tensors")
        for k, v in info["meta"].items():
            if k in ("general.name", "general.file_type", "general.quantization_version",
                     "general.architecture", "general.size_label") or "quant" in k.lower():
                print("   ", k, "=", v)
        for ty, n in sorted(info["types"].items(), key=lambda x: -x[1]):
            print("    type %3d %-16s : %4d tensors" % (ty, UPSTREAM.get(ty, "CUSTOM (fork)"), n))


if __name__ == "__main__":
    main(sys.argv[1:])
