#!/usr/bin/env python3
"""Differential x86-64 instruction tester for the General-Transistor emulator.

Generates structured random instructions, computes the architectural result
with Unicorn (a known-good x86 emulator), runs the same cases through
build/bin/gt_x86_probe.exe, and reports every divergence in registers, flags
or memory.  This is how CPU semantics bugs are found without guessing.
"""
import argparse
import os
import random
import subprocess
import sys
import tempfile

try:
    from unicorn import (Uc, UC_ARCH_X86, UC_MODE_64, UcError,
                         UC_ERR_INSN_INVALID, UC_ERR_READ_UNMAPPED,
                         UC_ERR_WRITE_UNMAPPED, UC_ERR_FETCH_UNMAPPED,
                         UC_ERR_EXCEPTION)
    from unicorn.x86_const import (
        UC_X86_REG_RAX, UC_X86_REG_RCX, UC_X86_REG_RDX, UC_X86_REG_RBX,
        UC_X86_REG_RSP, UC_X86_REG_RBP, UC_X86_REG_RSI, UC_X86_REG_RDI,
        UC_X86_REG_R8, UC_X86_REG_R9, UC_X86_REG_R10, UC_X86_REG_R11,
        UC_X86_REG_R12, UC_X86_REG_R13, UC_X86_REG_R14, UC_X86_REG_R15,
        UC_X86_REG_EFLAGS,
        UC_X86_REG_XMM0,
    )
except Exception as exc:  # pragma: no cover
    print("unicorn is required: pip install unicorn", exc)
    raise SystemExit(1)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROBE = os.path.join(ROOT, "build", "bin", "gt_x86_probe.exe")
CODE_ADDR = 0x1000
DATA_ADDR = 0x2000
STACK_ADDR = 0x8000
MEM_SIZE = 64

GPR_REGS = [UC_X86_REG_RAX, UC_X86_REG_RCX, UC_X86_REG_RDX, UC_X86_REG_RBX,
            UC_X86_REG_RSP, UC_X86_REG_RBP, UC_X86_REG_RSI, UC_X86_REG_RDI,
            UC_X86_REG_R8, UC_X86_REG_R9, UC_X86_REG_R10, UC_X86_REG_R11,
            UC_X86_REG_R12, UC_X86_REG_R13, UC_X86_REG_R14, UC_X86_REG_R15]

INTERESTING = [0, 1, 2, 3, 7, 8, 0x0f, 0x10, 0x7f, 0x80, 0xff, 0x100,
               0x7fff, 0x8000, 0xffff, 0x10000, 0x7fffffff, 0x80000000,
               0xffffffff, 0x100000000, 0x7fffffffffffffff,
               0x8000000000000000, 0xffffffffffffffff, 0x5555555555555555,
               0xaaaaaaaaaaaaaaaa, 0x123456789abcdef0, 0xdeadbeefcafebabe]


def rand64(rng):
    if rng.random() < 0.7:
        return rng.choice(INTERESTING)
    return rng.getrandbits(64)


def rand_mem(rng):
    return bytes(rng.getrandbits(8) for _ in range(MEM_SIZE))


def rex_byte(w=False, r=False, x=False, b=False):
    return 0x40 | (8 if w else 0) | (4 if r else 0) | (2 if x else 0) | (1 if b else 0)


class Case:
    def __init__(self, code, regs, flags, mem, tag=""):
        self.code = code
        self.regs = regs
        self.flags = flags
        self.mem = mem
        self.tag = tag

    def line(self):
        return " ".join([self.code.hex()] + ["%x" % r for r in self.regs] +
                        ["%x" % self.flags, self.mem.hex()])


def build_modrm(rng, reg, rex_x=False, rex_b=False, allow_reg=True,
                force_rip=False):
    """Return (modrm+sib+disp bytes, used_regs, rip_disp_pos).

    reg is the 3-bit modrm.reg field.  rex_b/rex_x select the extended base
    and index registers; used_regs maps GPR index -> address-preserving value.
    """
    style = rng.choice(["reg", "base", "base", "sib", "sib", "rip"])
    if not allow_reg and style == "reg":
        style = "base"
    if force_rip:
        style = "rip"
    used = {}
    if style == "reg":
        rm = rng.randrange(8)
        return bytes([0xC0 | (reg << 3) | rm]), used, None
    if style == "rip":
        return bytes([(reg << 3) | 0x05, 0, 0, 0, 0]), used, 1

    base = rng.randrange(8)
    mod = rng.choice([0, 1, 1, 2])
    if mod == 0 and base == 5:
        mod = 1
    used[base + (8 if rex_b else 0)] = DATA_ADDR + rng.randrange(0, 0x20)
    if style == "base":
        out = bytearray([(mod << 6) | (reg << 3) | base])
        if mod == 1:
            out.append(rng.randrange(0, 0x20))
        elif mod == 2:
            out += rng.randrange(0, 0x20).to_bytes(4, "little")
        return bytes(out), used, None
    index = rng.randrange(8)
    if index == 4 and not rex_x:
        index = 1  # index=100 means "no index" without REX.X
    scale = rng.choice([1, 2, 4, 8])
    used[index + (8 if rex_x else 0)] = rng.randrange(0, 2)
    sib = ((scale.bit_length() - 1) << 6) | (index << 3) | base
    out = bytearray([(mod << 6) | (reg << 3) | 4, sib])
    if mod == 1:
        out.append(rng.randrange(0, 0x10))
    elif mod == 2:
        out += rng.randrange(0, 0x20).to_bytes(4, "little")
    return bytes(out), used, None


def assemble(rng, prefix, opcode, rm, imm, regs, tag):
    rm_bytes, used, rip_pos = rm
    code = bytearray(prefix) + bytearray(opcode) + bytearray(rm_bytes)
    if imm is not None:
        code += imm
    if rip_pos is not None:
        target = DATA_ADDR + rng.randrange(0, 0x30)
        next_ip = CODE_ADDR + len(code)
        disp = (target - next_ip) & 0xffffffff
        pos = len(prefix) + len(opcode) + rip_pos
        code[pos:pos + 4] = disp.to_bytes(4, "little")
    for r, v in used.items():
        regs[r] = v
    return Case(bytes(code), regs, 0, rand_mem(rng), tag)


def base_prefix(rng, allow_66=True, rex_w=None):
    p = []
    if allow_66 and rng.random() < 0.25:
        p.append(0x66)
    if rex_w is None:
        rex_w = rng.random() < 0.5
    if rex_w:
        p.append(0x48)
    return p


def choose_rex(rng, allow_w=True):
    w = allow_w and rng.random() < 0.5
    r = rng.random() < 0.3
    x = rng.random() < 0.25
    b = rng.random() < 0.25
    return rex_byte(w, r, x, b), w, r, x, b


def size_of(prefix):
    if any(0x48 <= p <= 0x4f and (p & 8) for p in prefix):
        return 8
    if 0x66 in prefix:
        return 2
    return 4


def with_rex(legacy, rex, need_rex):
    return list(legacy) + ([rex] if need_rex else [])


def gen_alu(rng):
    acc = [0x04, 0x05, 0x0c, 0x0d, 0x14, 0x15, 0x1c, 0x1d,
           0x24, 0x25, 0x2c, 0x2d, 0x34, 0x35, 0x3c, 0x3d]
    rmops = [0x00, 0x01, 0x02, 0x03, 0x08, 0x09, 0x0a, 0x0b,
             0x10, 0x11, 0x12, 0x13, 0x18, 0x19, 0x1a, 0x1b,
             0x20, 0x21, 0x22, 0x23, 0x28, 0x29, 0x2a, 0x2b,
             0x30, 0x31, 0x32, 0x33, 0x38, 0x39, 0x3a, 0x3b]
    regs = [rand64(rng) for _ in range(16)]
    legacy = [0x66] if rng.random() < 0.25 else []
    rex, w, r, x, b = choose_rex(rng)
    prefix = with_rex(legacy, rex, r or x or b or w)
    sz = size_of(prefix)
    if rng.random() < 0.5:
        op = rng.choice(acc)
        byte_form = (op & 1) == 0
        osz = 1 if byte_form else sz
        if byte_form:
            imm = bytes([rng.getrandbits(8)])
        elif osz == 2:
            imm = rng.getrandbits(16).to_bytes(2, "little")
        else:
            imm = rng.getrandbits(32).to_bytes(4, "little")
        return Case(bytes(prefix + [op]) + imm, regs, 0, rand_mem(rng), "alu-acc")
    op = rng.choice(rmops)
    rm = build_modrm(rng, rng.randrange(8), x, b)
    return assemble(rng, prefix, [op], rm, None, regs, "alu-rm")


def gen_group1(rng):
    regs = [rand64(rng) for _ in range(16)]
    legacy = [0x66] if rng.random() < 0.25 else []
    rex, w, r, x, b = choose_rex(rng)
    prefix = with_rex(legacy, rex, r or x or b or w)
    osz = size_of(prefix)
    op = rng.choice([0x80, 0x81, 0x83])
    subop = rng.randrange(8)
    rm = build_modrm(rng, subop, x, b)
    if op == 0x80:
        imm = bytes([rng.getrandbits(8)])
    elif op == 0x81:
        imm = (rng.getrandbits(16).to_bytes(2, "little") if osz == 2
               else rng.getrandbits(32).to_bytes(4, "little"))
    else:
        imm = bytes([rng.getrandbits(8)])
    return assemble(rng, prefix, [op], rm, imm, regs, "grp1")


def gen_mov(rng):
    regs = [rand64(rng) for _ in range(16)]
    legacy = [0x66] if rng.random() < 0.25 else []
    rex, w, r, x, b = choose_rex(rng)
    prefix = with_rex(legacy, rex, r or x or b or w)
    op = rng.choice([0x88, 0x89, 0x8a, 0x8b])
    rm = build_modrm(rng, rng.randrange(8), x, b)
    return assemble(rng, prefix, [op], rm, None, regs, "mov")


def gen_mov_imm(rng):
    regs = [rand64(rng) for _ in range(16)]
    legacy = [0x66] if rng.random() < 0.25 else []
    rex, w, r, x, b = choose_rex(rng)
    prefix = with_rex(legacy, rex, r or x or b or w)
    osz = size_of(prefix)
    op = rng.choice([0xc6, 0xc7])
    rm = build_modrm(rng, 0, x, b)
    if op == 0xc6:
        imm = bytes([rng.getrandbits(8)])
    elif osz == 2:
        imm = rng.getrandbits(16).to_bytes(2, "little")
    else:
        imm = rng.getrandbits(32).to_bytes(4, "little")
    return assemble(rng, prefix, [op], rm, imm, regs, "mov-imm")


def gen_shift(rng):
    regs = [rand64(rng) for _ in range(16)]
    legacy = [0x66] if rng.random() < 0.25 else []
    rex, w, r, x, b = choose_rex(rng)
    prefix = with_rex(legacy, rex, r or x or b or w)
    op = rng.choice([0xc0, 0xc1, 0xd0, 0xd1, 0xd2, 0xd3])
    subop = rng.choice([0, 1, 4, 5, 6, 7])  # skip RCL/RCR
    rm = build_modrm(rng, subop, x, b)
    imm = None
    if op in (0xc0, 0xc1):
        imm = bytes([rng.choice([0, 1, 2, 3, 7, 8, 15, 16, 31, 32, 63, 64,
                                 rng.getrandbits(8)])])
    elif op in (0xd2, 0xd3):
        regs[1] = rng.choice([0, 1, 2, 3, 7, 8, 15, 16, 31, 32, 63, 64,
                              rng.getrandbits(8)])
    return assemble(rng, prefix, [op], rm, imm, regs, "shift")


def gen_grp3(rng):
    regs = [rand64(rng) for _ in range(16)]
    legacy = [0x66] if rng.random() < 0.25 else []
    rex, w, r, x, b = choose_rex(rng)
    prefix = with_rex(legacy, rex, r or x or b or w)
    osz = size_of(prefix)
    op = rng.choice([0xf6, 0xf7])
    subop = rng.choice([0, 2, 3, 4, 5, 6, 7])
    rm = build_modrm(rng, subop, x, b)
    imm = None
    if subop == 0:
        imm = (bytes([rng.getrandbits(8)]) if op == 0xf6 else
               (rng.getrandbits(16).to_bytes(2, "little") if osz == 2
                else rng.getrandbits(32).to_bytes(4, "little")))
    if subop in (6, 7):
        d = rng.choice([1, 2, 3, 5, 7, 0xffffffff, 0x100000001,
                        rng.getrandbits(32) | 1])
        regs[2] = 0
        regs[0] = (d * rng.randrange(1, 1000)) & 0xffffffffffffffff
        if subop == 7:
            regs[0] = regs[0] & 0x7fffffffffffffff
    return assemble(rng, prefix, [op], rm, imm, regs, "grp3")


def gen_incdec(rng):
    regs = [rand64(rng) for _ in range(16)]
    legacy = [0x66] if rng.random() < 0.25 else []
    rex, w, r, x, b = choose_rex(rng)
    prefix = with_rex(legacy, rex, r or x or b or w)
    op = rng.choice([0xfe, 0xff])
    subop = rng.choice([0, 1])
    rm = build_modrm(rng, subop, x, b)
    return assemble(rng, prefix, [op], rm, None, regs, "incdec")


def gen_0f_movx(rng):
    regs = [rand64(rng) for _ in range(16)]
    legacy = [0x66] if rng.random() < 0.25 else []
    rex, w, r, x, b = choose_rex(rng)
    prefix = with_rex(legacy, rex, r or x or b or w)
    op = rng.choice([0xb6, 0xb7, 0xbe, 0xbf])
    rm = build_modrm(rng, rng.randrange(8), x, b)
    return assemble(rng, prefix, [0x0f, op], rm, None, regs, "movx")


def gen_0f_imul(rng):
    regs = [rand64(rng) for _ in range(16)]
    legacy = [0x66] if rng.random() < 0.25 else []
    rex, w, r, x, b = choose_rex(rng)
    prefix = with_rex(legacy, rex, r or x or b or w)
    rm = build_modrm(rng, rng.randrange(8), x, b)
    return assemble(rng, prefix, [0x0f, 0xaf], rm, None, regs, "imul0f")


def gen_imul_imm(rng):
    regs = [rand64(rng) for _ in range(16)]
    legacy = [0x66] if rng.random() < 0.25 else []
    rex, w, r, x, b = choose_rex(rng)
    prefix = with_rex(legacy, rex, r or x or b or w)
    osz = size_of(prefix)
    op = rng.choice([0x69, 0x6b])
    rm = build_modrm(rng, rng.randrange(8), x, b)
    if op == 0x6b:
        imm = bytes([rng.getrandbits(8)])
    elif osz == 2:
        imm = rng.getrandbits(16).to_bytes(2, "little")
    else:
        imm = rng.getrandbits(32).to_bytes(4, "little")
    return assemble(rng, prefix, [op], rm, imm, regs, "imul-imm")


def gen_cmov(rng):
    regs = [rand64(rng) for _ in range(16)]
    legacy = [0x66] if rng.random() < 0.25 else []
    rex, w, r, x, b = choose_rex(rng)
    prefix = with_rex(legacy, rex, r or x or b or w)
    cc = rng.randrange(16)
    rm = build_modrm(rng, rng.randrange(8), x, b)
    return assemble(rng, prefix, [0x0f, 0x40 + cc], rm, None, regs, "cmov")


def gen_setcc(rng):
    regs = [rand64(rng) for _ in range(16)]
    rex, w, r, x, b = choose_rex(rng, allow_w=False)
    prefix = with_rex([], rex, r or x or b)
    cc = rng.randrange(16)
    rm = build_modrm(rng, 0, x, b)
    return assemble(rng, prefix, [0x0f, 0x90 + cc], rm, None, regs, "setcc")


def gen_bt(rng):
    regs = [rand64(rng) for _ in range(16)]
    legacy = [0x66] if rng.random() < 0.25 else []
    rex, w, r, x, b = choose_rex(rng)
    prefix = with_rex(legacy, rex, r or x or b or w)
    if rng.random() < 0.5:
        op = rng.choice([0xa3, 0xab, 0xb3, 0xbb])
        rm = build_modrm(rng, rng.randrange(8), x, b)
        return assemble(rng, prefix, [0x0f, op], rm, None, regs, "bt")
    sub = rng.choice([4, 5, 6, 7])
    rm = build_modrm(rng, sub, x, b)
    imm = bytes([rng.choice([0, 1, 7, 8, 15, 16, 31, 32, 63, 64,
                             rng.getrandbits(8)])])
    return assemble(rng, prefix, [0x0f, 0xba], rm, imm, regs, "bt")


def gen_bitscan(rng):
    regs = [rand64(rng) for _ in range(16)]
    legacy = [0x66] if rng.random() < 0.25 else []
    rex, w, r, x, b = choose_rex(rng)
    pfx = []
    if rng.random() < 0.5:
        pfx.append(0xf3)  # TZCNT/LZCNT; legacy prefixes precede REX
    prefix = pfx + with_rex(legacy, rex, r or x or b or w)
    op = rng.choice([0xbc, 0xbd])
    rm = build_modrm(rng, rng.randrange(8), x, b)
    return assemble(rng, prefix, [0x0f, op], rm, None, regs, "bitscan")


def gen_lea(rng):
    regs = [rand64(rng) for _ in range(16)]
    legacy = [0x66] if rng.random() < 0.25 else []
    rex, w, r, x, b = choose_rex(rng)
    prefix = with_rex(legacy, rex, r or x or b or w)
    rm = build_modrm(rng, rng.randrange(8), x, b, allow_reg=False)
    return assemble(rng, prefix, [0x8d], rm, None, regs, "lea")


def gen_movsxd(rng):
    regs = [rand64(rng) for _ in range(16)]
    rex, w, r, x, b = choose_rex(rng)
    prefix = with_rex([], rex, r or x or b or w)
    rm = build_modrm(rng, rng.randrange(8), x, b)
    return assemble(rng, prefix, [0x63], rm, None, regs, "movsxd")


def gen_string(rng):
    regs = [rand64(rng) for _ in range(16)]
    op = rng.choice([0xa4, 0xa5, 0xa6, 0xa7, 0xaa, 0xab, 0xac, 0xad, 0xae, 0xaf])
    prefix = []
    if rng.random() < 0.5:
        prefix.append(rng.choice([0xf3, 0xf2, 0x66]))
    if rng.random() < 0.5:
        prefix.append(0x48)
    regs[1] = rng.randrange(0, 12)          # RCX count
    regs[6] = DATA_ADDR + rng.randrange(0, 0x30)   # RSI
    regs[7] = DATA_ADDR + rng.randrange(0, 0x30)   # RDI
    regs[4] = STACK_ADDR - 0x40
    flags = 0x2
    if rng.random() < 0.5:
        flags |= 1 << 10
    return Case(bytes(prefix + [op]), regs, flags, rand_mem(rng), "string")


GENERATORS = {
    "alu": gen_alu,
    "grp1": gen_group1,
    "mov": gen_mov,
    "movimm": gen_mov_imm,
    "shift": gen_shift,
    "grp3": gen_grp3,
    "incdec": gen_incdec,
    "movx": gen_0f_movx,
    "imul0f": gen_0f_imul,
    "imulimm": gen_imul_imm,
    "cmov": gen_cmov,
    "setcc": gen_setcc,
    "bt": gen_bt,
    "bitscan": gen_bitscan,
    "lea": gen_lea,
    "movsxd": gen_movsxd,
    "string": gen_string,
}


def unicorn_run(code, regs, flags, mem):
    uc = Uc(UC_ARCH_X86, UC_MODE_64)
    uc.mem_map(0, 0x10000)
    uc.mem_write(CODE_ADDR, code)
    uc.mem_write(DATA_ADDR, mem)
    for i, reg in enumerate(GPR_REGS):
        uc.reg_write(reg, regs[i])
    uc.reg_write(UC_X86_REG_EFLAGS, flags)
    try:
        uc.emu_start(CODE_ADDR, CODE_ADDR + len(code), count=1)
    except UcError as err:
        return None, err.errno
    out_regs = [uc.reg_read(r) for r in GPR_REGS]
    out_flags = uc.reg_read(UC_X86_REG_EFLAGS)
    out_mem = bytes(uc.mem_read(DATA_ADDR, MEM_SIZE))
    out_xmm = []
    for x in range(16):
        b = uc.reg_read(UC_X86_REG_XMM0 + x)
        if isinstance(b, int):
            b = b.to_bytes(16, "little")
        out_xmm.append(int.from_bytes(b[:8], "little"))
        out_xmm.append(int.from_bytes(b[8:], "little"))
    return (out_regs, out_flags, out_mem, out_xmm), None


FLAG_MASK = (1 << 0) | (1 << 6) | (1 << 7) | (1 << 11) | (1 << 10)


def parse_probe(lines):
    out = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith("O "):
            t = line.split()
            regs = [int(x, 16) for x in t[1:17]]
            flags = int(t[17], 16)
            mem = bytes.fromhex(t[18])
            xmm = [int(x, 16) for x in t[19:51]]
            out.append(("O", regs, flags, mem, xmm))
        elif line.startswith("F "):
            out.append(("F", line[2:]))
        else:
            out.append(("E", line))
    return out


def describe_diff(exp, got):
    if got[0] != "O":
        return "probe=%s" % (got,)
    er, ef, em, ex = exp[0], exp[1], exp[2], exp[3]
    gr, gf, gm, gx = got[1], got[2], got[3], got[4]
    parts = []
    names = ["rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
             "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"]
    for i in range(16):
        if er[i] != gr[i]:
            parts.append("%s=%x want %x" % (names[i], gr[i], er[i]))
    if (ef & FLAG_MASK) != (gf & FLAG_MASK):
        parts.append("flags=%x want %x (cf=%d zf=%d sf=%d of=%d df=%d)" % (
            gf & FLAG_MASK, ef & FLAG_MASK,
            bool(ef & 1), bool(ef & 0x40), bool(ef & 0x80),
            bool(ef & 0x800), bool(ef & 0x400)))
    if em != gm:
        diff = next(i for i in range(MEM_SIZE) if em[i] != gm[i])
        parts.append("mem[%d]=%02x want %02x" % (diff, gm[diff], em[diff]))
    for i in range(32):
        if ex[i] != gx[i]:
            parts.append("xmm%d.%s=%x want %x" % (
                i // 2, "lo" if i % 2 == 0 else "hi", gx[i], ex[i]))
    return "; ".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--only", default=None)
    ap.add_argument("--max-show", type=int, default=25)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    gens = GENERATORS
    if args.only:
        gens = {k: v for k, v in GENERATORS.items() if k in args.only.split(",")}

    cases = []
    for _ in range(args.n):
        name = rng.choice(list(gens))
        cases.append(gens[name](rng))

    tmp = os.path.join(tempfile.gettempdir(), "gt_x86_cases.txt")
    with open(tmp, "w", encoding="ascii") as f:
        for c in cases:
            f.write(c.line() + "\n")
    proc = subprocess.run([PROBE, tmp], capture_output=True, text=True)
    if proc.returncode != 0:
        print("probe failed rc=%d\n%s\n%s" % (proc.returncode, proc.stdout[:2000],
                                              proc.stderr[:2000]))
        return 2
    got = parse_probe(proc.stdout.splitlines())
    if len(got) != len(cases):
        print("probe produced %d results for %d cases" % (len(got), len(cases)))
        return 2

    mismatches = 0
    shown = 0
    by_tag = {}
    for c, g in zip(cases, got):
        exp, uerr = unicorn_run(c.code, c.regs, c.flags, c.mem)
        if exp is None:
            if g[0] == "O":
                mismatches += 1
                by_tag[c.tag] = by_tag.get(c.tag, 0) + 1
                if shown < args.max_show:
                    shown += 1
                    print("MISMATCH %s code=%s unicorn-fault=%s but probe executed" %
                          (c.tag, c.code.hex(), uerr))
            continue
        d = describe_diff(exp, g)
        if d:
            mismatches += 1
            by_tag[c.tag] = by_tag.get(c.tag, 0) + 1
            if shown < args.max_show:
                shown += 1
                print("MISMATCH %s code=%s\n  %s\n  init regs=%s flags=%x mem=%s" %
                      (c.tag, c.code.hex(), d,
                       " ".join("%x" % r for r in c.regs), c.flags, c.mem.hex()))
    print("\n%d/%d cases mismatched" % (mismatches, len(cases)))
    if by_tag:
        print("by template:", dict(sorted(by_tag.items(), key=lambda kv: -kv[1])))
    return 0 if mismatches == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
