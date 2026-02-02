"""
Huffman coding utilities with a static per-payload codebook.

Provides helpers to:
- build a Huffman codebook from integer symbols,
- encode symbol streams to a bitstream, and
- decode bitstreams using a stored codebook and EOF symbol.
"""
import heapq
from collections import defaultdict
from typing import List, Tuple, Dict

from fl_compression.bitstream import BitWriter, BitReader


class HuffmanNode:
    """Node used to build the Huffman tree."""
    __slots__ = ("symbol", "freq", "left", "right")
    def __init__(self, symbol=None, freq=0, left=None, right=None):
        self.symbol = symbol
        self.freq = freq
        self.left = left
        self.right = right

    def __lt__(self, other: "HuffmanNode") -> bool:
        return self.freq < other.freq


def huffman_build_codebook(values: List[int]) -> Tuple[Dict[int, str], int]:
    """
    Build a Huffman codebook from integer symbols.

    Returns:
      (codebook, eof_symbol)
    """
    eof = -1
    s = set(values)
    while eof in s:
        eof -= 1

    freq = defaultdict(int)
    for v in values:
        freq[v] += 1
    freq[eof] = 1

    heap: List[HuffmanNode] = [HuffmanNode(sym, fr) for sym, fr in freq.items()]
    heapq.heapify(heap)

    if len(heap) == 1:
        only = heap[0]
        root = HuffmanNode(None, only.freq, left=only, right=None)
    else:
        while len(heap) > 1:
            a = heapq.heappop(heap)
            b = heapq.heappop(heap)
            parent = HuffmanNode(None, a.freq + b.freq, left=a, right=b)
            heapq.heappush(heap, parent)
        root = heap[0]

    codebook: Dict[int, str] = {}

    def dfs(node: HuffmanNode, prefix: str) -> None:
        if node.left is None and node.right is None:
            codebook[node.symbol] = prefix if prefix else "0"
            return
        if node.left is not None:
            dfs(node.left, prefix + "0")
        if node.right is not None:
            dfs(node.right, prefix + "1")

    dfs(root, "")
    return codebook, eof


def huffman_encode(values: List[int], codebook: Dict[int, str], eof: int) -> bytes:
    """
    Encode integer symbols using a Huffman codebook and append EOF.
    """
    bw = BitWriter()
    for v in values:
        bw.write_bitstring(codebook[v])
    bw.write_bitstring(codebook[eof])
    return bw.finish()


def huffman_decode(data: bytes, reverse: Dict[str, int], eof: int, count_hint: int) -> List[int]:
    """
    Decode a Huffman-encoded bitstream back into integer symbols.

    Decoding stops on EOF or once count_hint symbols are produced.
    """
    br = BitReader(data)
    out: List[int] = []
    code = ""
    while True:
        b = br.read_bit()
        if b is None:
            break
        code += ("1" if b == 1 else "0")
        sym = reverse.get(code)
        if sym is None:
            continue
        if sym == eof:
            break
        out.append(sym)
        code = ""
        if count_hint > 0 and len(out) >= count_hint:
            break
    return out
