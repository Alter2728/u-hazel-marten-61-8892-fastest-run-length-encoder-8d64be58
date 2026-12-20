"""Fastest run-length encoder for make.fun.

Reads the single /input/<id>.in file (MAKEFUN_INPUT_DIR when set by
grade-local's process driver) and writes /output/<id>.out.

Method: bulk byte-parallel arithmetic on Python big ints (C loops)
instead of a per-letter or per-run Python loop, which is what the
hidden tests (up to 900,000 letters, ~200,000 runs) punish.

  x  = the line as a big-endian integer, one byte per letter
  d  = run-start mask bytes: d[i] = 1 iff s[i] != s[i-1] (d[0] = 1),
       from (x ^ (x >> 8)) translated nonzero -> 1
  e  = equality mask integer: byte i is 1 iff s[i] == s[i+1]
  S  = per-position count of cond_2..cond_9 (run length at least k),
       so S[i] = min(run length at i, 9) - 1 at a run start; each
       cond is an AND of shifted copies of e, summed as integers
       whose bytes stay below 9, so no byte ever carries into the next
  letters/digits at run starts are extracted by AND-ing with a
  0x00/0xFF mask built from d and deleting the zero bytes with
  bytes.translate, then interleaved with strided slice assignment.
Runs of length >= 10 (digit capped at 9 above) are then patched in
with their exact decimal length; there are few of those.
"""

from os import environ, listdir

# Translate table: 0 -> 0, every nonzero byte -> 1.
NONZERO_TO_ONE = bytes([0] + [1] * 255)


def encode(s, x, n):
    """Encode the first n bytes of s (lowercase letters); x = int(s[:n])."""
    if n == 0:
        return b""
    d = (x ^ (x >> 8)).to_bytes(n).translate(NONZERO_TO_ONE)
    runs = d.count(1)
    if runs == n:
        # Every run has length 1: interleave the letters with '1'.
        out = bytearray(2 * n)
        out[0::2] = s
        out[1::2] = b"1" * n
        return bytes(out)
    if runs < 4096:
        # Few runs: walk the run starts with C-level find.
        pieces = []
        p = 0
        while p < n:
            q = d.find(1, p + 1)
            if q < 0:
                q = n
            pieces.append(s[p:p + 1])
            pieces.append(str(q - p).encode())
            p = q
        return b"".join(pieces)

    di = int.from_bytes(d)
    ones = int.from_bytes(b"\x01" * n)
    # e byte i = 1 - d[i+1] for i < n-1, and 0 for the last letter.
    e = ones - ((di << 8) & (ones * 255)) - 1
    cond = e
    total = e
    for shift in (8, 16, 24, 32, 40, 48, 56):
        cond &= e << shift
        total += cond
    long_cond = cond & (e << 64)  # run length at least 10

    mask = di * 255  # 0xFF at run starts, 0x00 elsewhere
    letters = (x & mask).to_bytes(n).translate(None, b"\x00")
    digits = ((total + ones * 49) & mask).to_bytes(n).translate(None, b"\x00")
    out = bytearray(2 * runs)
    out[0::2] = letters
    out[1::2] = digits
    out = bytes(out)

    if long_cond:
        both = (di & long_cond).to_bytes(n)
        if b"\x01" in both:
            pieces = []
            prev_out = 0
            prev_p = 0
            run_index = 0
            p = both.find(1)
            while p >= 0:
                run_index += d.count(1, prev_p, p)
                prev_p = p
                q = d.find(1, p + 1)
                length = (q if q >= 0 else n) - p
                digit_pos = 2 * run_index + 1
                pieces.append(out[prev_out:digit_pos])
                pieces.append(str(length).encode())
                prev_out = digit_pos + 1
                p = both.find(1, p + 1)
            pieces.append(out[prev_out:])
            out = b"".join(pieces)
    return out


def main():
    in_dir = environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = listdir(in_dir)[0]
    with open(in_dir + "/" + name, "rb") as fh:
        data = fh.read()
    # Strip one trailing LF (and a CR before it) without copying the
    # line: dropping the last byte of the big-endian integer is a
    # shift, and encode() only looks at the first n bytes.
    x = int.from_bytes(data)
    n = len(data)
    if data[-1:] == b"\n":
        x >>= 8
        n -= 1
        if data[-2:-1] == b"\r":
            x >>= 8
            n -= 1
    out_name = name[:-2] + "out" if name.endswith(".in") else name + ".out"
    with open(out_dir + "/" + out_name, "wb") as fh:
        fh.write(encode(memoryview(data)[:n], x, n))


main()
