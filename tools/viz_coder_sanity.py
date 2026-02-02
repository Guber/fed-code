from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, List

import matplotlib.pyplot as plt

from fl_compression.bitstream import BitWriter
from fl_compression.coders.elias import elias_gamma_write, elias_delta_write
from fl_compression.coders.exp_golomb import exp_golomb_write
from fl_compression.coders.golomb_rice import golomb_rice_write
from fl_compression.coders.varint import varint_encode_unsigned, varint_codeword_bits


# ---------- theory helpers ----------

def gamma_bits_theory(x: int) -> int:
    return 2 * (x.bit_length() - 1) + 1  # x>=1

def delta_bits_theory(x: int) -> int:
    n = x.bit_length()
    return gamma_bits_theory(n) + (n - 1)

def rice_bits_theory(u: int, k: int) -> int:
    q = u >> k
    return (q + 1) + k

def exp_golomb_bits_theory(u: int, k: int) -> int:
    # Unsigned Exp-Golomb of order k (k>=0), u>=0
    if k < 0:
        raise ValueError("k must be >= 0")
    if u < 0:
        raise ValueError("u must be >= 0 for unsigned Exp-Golomb")

    code_num = u + (1 << k)          # u + 2^k
    m = code_num.bit_length() - 1    # floor(log2(code_num))
    return 2 * m - k + 1

def measured_bits_one(encoder: Callable[[BitWriter], None]) -> int:
    bw = BitWriter()
    encoder(bw)
    bw.finish()
    return bw.bits_written

def varint_bits_measured_single_bitpacked(u: int, payload_bits: int) -> int:
    bw = BitWriter()
    mask = (1 << payload_bits) - 1
    x = int(u)

    while True:
        chunk = x & mask
        x >>= payload_bits
        cont = 1 if x != 0 else 0

        # IMPORTANT: this matches the encoder layout used in varint_encode_unsigned_stream
        bw.write_bits(cont, 1)
        bw.write_bits(chunk, payload_bits)

        if cont == 0:
            break

    bw.finish()
    return bw.bits_written

def validate_curve(spec: CurveSpec, max_mismatches: int = 1) -> None:
    mismatches = 0
    for u in spec.us:
        t = spec.theory_fn(u)
        m = spec.measured_fn(u)
        if t != m:
            mismatches += 1
            print(f"[MISMATCH] {spec.name}: u={u} theory={t} measured={m}")
            if mismatches >= max_mismatches:
                raise AssertionError(f"{spec.name}: theory != measured (first mismatch shown above)")

@dataclass
class CurveSpec:
    name: str
    us: List[int]
    theory_fn: Callable[[int], int]
    measured_fn: Callable[[int], int]

def make_us(max_u: int = 4096) -> List[int]:
    # dense small + sparse larger for nice curve
    us = list(range(0, 4096))
    #us = list(range(0, 256))
    #step = 16
    #v = 256
    #while v <= max_u:
    #    us.append(v)
    #    v += step
    #    step = min(step * 2, 512)
    return sorted(set(us))

def plot_curve(spec: CurveSpec, out_path: str) -> None:
    xs = spec.us
    y_theory = [spec.theory_fn(u) for u in xs]
    y_meas = [spec.measured_fn(u) for u in xs]

    plt.figure(figsize=(9, 5))
    plt.plot(xs, y_theory, marker="o", linewidth=1, label="theory (bits)")
    plt.plot(xs, y_meas, marker="x", linewidth=0.5, label="measured (bits)")
    plt.xscale("symlog", linthresh=8)
    plt.xlabel("u (unsigned value)")
    plt.ylabel("bits per symbol")
    plt.title(spec.name)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()

def main():
    os.makedirs("plots", exist_ok=True)
    us = make_us(65536)

    # Elias Gamma: codes x>=1, so we measure u by mapping x=u+1
    gamma_spec = CurveSpec(
        name="Elias Gamma: theory vs measured",
        us=us,
        theory_fn=lambda u: gamma_bits_theory(u + 1),
        measured_fn=lambda u: measured_bits_one(lambda bw: elias_gamma_write(bw, u + 1)),
    )
    validate_curve(gamma_spec)
    plot_curve(gamma_spec, "plots/elias_gamma_bits.png")

    delta_spec = CurveSpec(
        name="Elias Delta: theory vs measured",
        us=us,
        theory_fn=lambda u: delta_bits_theory(u + 1),
        measured_fn=lambda u: measured_bits_one(lambda bw: elias_delta_write(bw, u + 1)),
    )
    validate_curve(delta_spec)
    plot_curve(delta_spec, "plots/elias_delta_bits.png")

    # Rice k examples
    for k in [0, 2, 4, 8]:
        rice_spec = CurveSpec(
            name=f"Golomb-Rice k={k}: theory vs measured",
            us=us,
            theory_fn=lambda u, kk=k: rice_bits_theory(u, kk),
            measured_fn=lambda u, kk=k: measured_bits_one(lambda bw: golomb_rice_write(bw, u, kk)),
        )
        validate_curve(rice_spec)
        plot_curve(rice_spec, f"plots/golomb_rice_k{k}_bits.png")

    # Exp-Golomb k examples
    for k in [0, 1, 2, 4, 8]:
        eg_spec = CurveSpec(
            name=f"Exp-Golomb k={k}: theory vs measured",
            us=us,
            theory_fn=lambda u, kk=k: exp_golomb_bits_theory(u, kk),
            measured_fn=lambda u, kk=k: measured_bits_one(lambda bw: exp_golomb_write(bw, u, kk)),
        )
        validate_curve(eg_spec)
        plot_curve(eg_spec, f"plots/exp_golomb_k{k}_bits.png")

    # Varint (7-bit byte aligned LEB128) and bit-packed variants
    for payload_bits, byte_aligned in [(7, True), (6, False), (5, False)]:
        name = f"Varint payload={payload_bits} ({'byte-aligned' if byte_aligned else 'bit-packed'})"
        out = f"plots/varint_p{payload_bits}_{'byte' if byte_aligned else 'bit'}_bits.png"

        def measured(u: int, pb=payload_bits, ba=byte_aligned) -> int:
            if ba:
                b = varint_encode_unsigned(u, payload_bits=pb, byte_aligned=True)
                return len(b) * 8
            # true measured bit-packed encoding:
            return varint_bits_measured_single_bitpacked(u, pb)

        spec = CurveSpec(
            name=name,
            us=us,
            theory_fn=lambda u, pb=payload_bits, ba=byte_aligned: varint_codeword_bits(u, pb, ba),
            measured_fn=measured,
        )

        validate_curve(spec)
        plot_curve(spec, out)

    print("Wrote plots to ./plots/")
    for fn in sorted(os.listdir("plots")):
        print(" -", os.path.join("plots", fn))

if __name__ == "__main__":
    main()
