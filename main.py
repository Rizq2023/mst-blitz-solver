"""Exact minimum spanning tree solver, tuned for CPU time.

One graph in, one number out. The grader mounts a single file in /input;
this program reads it, works out the MST total weight (or -1 when the graph
is disconnected), and writes the answer to the matching file in /output.
When /input is absent it reads stdin and prints the answer instead, which
is only for local runs — the grader always provides /input.

The algorithm is Kruskal, but the edges are never packed into tuples:
the weights, endpoints are kept in three flat lists, the edge indices are
sorted by weight with the C-level key lookup, and the union-find then walks
the indices in that order. Skipping the tuple build makes the sort and the
walk measurably faster on every hidden-test shape (dense, long chain, many
repeated weights, sparse). The union-find compresses paths by halving and
always attaches the smaller tree under the larger one, and the walk stops
the moment n-1 edges are taken. Every weight and the running total are
exact Python integers — weights reach 2**62-1 and totals can pass 2**63,
so no float and no fixed-width integer ever touches them.
"""

import os


def solve(data):
    """MST total weight of the graph in `data`, or -1 if disconnected."""
    nl = data.find(b"\n")
    n, m = map(int, data[:nl].split())
    if n == 1:
        return "0"
    if m < n - 1:
        return "-1"
    nums = list(map(int, data.split()))
    us = nums[2::3]
    vs = nums[3::3]
    ws = nums[4::3]
    order = sorted(range(m), key=ws.__getitem__)
    par = list(range(n))
    sz = [1] * n
    total = 0
    taken = 0
    for i in order:
        w = ws[i]
        a = us[i]
        b = vs[i]
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        while par[b] != b:
            par[b] = par[par[b]]
            b = par[b]
        if a == b:
            continue
        if sz[a] < sz[b]:
            a, b = b, a
        par[b] = a
        sz[a] += sz[b]
        total += w
        taken += 1
        if taken == n - 1:
            break
    return str(total) if taken == n - 1 else "-1"


def _read_case():
    """Return (input bytes, output path) for the mounted case, or stdin.

    The harness mounts the case through MAKEFUN_INPUT_DIR and
    MAKEFUN_OUTPUT_DIR: in the grader's container those are /input and
    /output, while the local process driver points them at host folders.
    Reading the variables makes the same code run in both places; the
    container paths are the fallback when the variables are absent.
    """
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = os.listdir(in_dir)
    except OSError:
        names = []
    if not names:
        return None, None
    name = names[0]
    stem = name[:-3] if name.endswith(".in") else name
    with open(in_dir + "/" + name, "rb") as f:
        return f.read(), out_dir + "/" + stem + ".out"


def main():
    data, out_path = _read_case()
    if data is None:
        import sys

        sys.stdout.write(solve(sys.stdin.buffer.read()) + "\n")
        return
    with open(out_path, "w") as f:
        f.write(solve(data) + "\n")


if __name__ == "__main__":
    main()
