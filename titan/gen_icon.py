import struct, zlib

w = h = 32


def px(x, y):
    cx = cy = 15.5
    d = ((x - cx) ** 2 + (y - cy) ** 2) ** 0.5
    if d < 8:
        return (40, 200, 180, 255)
    if d < 12:
        return (20, 90, 110, 255)
    return (0, 0, 0, 0)


raw = b"".join(b"\x00" + b"".join(bytes(px(x, y)) for x in range(w)) for y in range(h))


def chunk(t, d):
    c = t + d
    return struct.pack(">I", len(d)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)


png = (
    b"\x89PNG\r\n\x1a\n"
    + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
    + chunk(b"IDAT", zlib.compress(raw, 9))
    + chunk(b"IEND", b"")
)
open("C:/LocalLLM/titan/assets/tray.png", "wb").write(png)
print("icon bytes", len(png))
