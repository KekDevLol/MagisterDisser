from math import isfinite
from struct import pack, unpack, unpack_from


def quantize_int8(vector: bytes) -> bytes:
    if not vector or len(vector) % 4:
        raise ValueError("Expected a non-empty float32 vector")
    values = unpack(f"<{len(vector) // 4}f", vector)
    if not all(map(isfinite, values)):
        raise ValueError("Vector contains non-finite values")
    scale = max(max(map(abs, values)) / 127, 2 ** -149)
    return pack("<f", scale) + pack(f"<{len(values)}b", *(round(value / scale) for value in values))


def dequantize_int8(vector: bytes, dimensions: int) -> bytes:
    if dimensions < 1 or len(vector) != dimensions + 4:
        raise ValueError("Quantized vector dimensions do not match")
    scale, = unpack_from("<f", vector)
    if not isfinite(scale) or scale <= 0:
        raise ValueError("Invalid int8 scale")
    values = unpack_from(f"<{dimensions}b", vector, 4)
    try:
        return pack(f"<{dimensions}f", *(value * scale for value in values))
    except OverflowError as error:
        raise ValueError("Decoded vector exceeds float32 range") from error
