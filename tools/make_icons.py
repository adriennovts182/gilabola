from PIL import Image, ImageDraw, ImageFont
import math
def icon(size, pad=0.0, rounded=True):
    S = size * 4
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    r = int(S * 0.22) if rounded else 0
    # pitch stripes
    base = Image.new("RGBA", (S, S))
    bd = ImageDraw.Draw(base)
    n = 6
    for i in range(n):
        bd.rectangle([i * S // n, 0, (i + 1) * S // n, S], fill=(31, 107, 58) if i % 2 == 0 else (20, 80, 42))
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, S - 1, S - 1], radius=r, fill=255)
    im.paste(base, (0, 0), mask)
    d = ImageDraw.Draw(im)
    c = S / 2
    inner = S * (1 - 2 * pad)
    # centre circle + halfway line (chalk)
    w = max(2, int(S * 0.012))
    d.line([(c, c - inner * 0.48), (c, c + inner * 0.48)], fill=(255, 255, 255, 90), width=w)
    R = inner * 0.30
    d.ellipse([c - R, c - R, c + R, c + R], outline=(255, 255, 255, 90), width=w)
    # football
    br = inner * 0.20
    d.ellipse([c - br, c - br, c + br, c + br], fill=(255, 255, 255, 255), outline=(17, 32, 22, 255), width=max(2, int(S * 0.008)))
    pr = br * 0.42
    pts = [(c + pr * math.cos(math.radians(-90 + 72 * k)), c + pr * math.sin(math.radians(-90 + 72 * k))) for k in range(5)]
    d.polygon(pts, fill=(17, 32, 22, 255))
    for (x, y) in pts:
        ang = math.atan2(y - c, x - c)
        d.line([(x, y), (c + br * math.cos(ang), c + br * math.sin(ang))], fill=(17, 32, 22, 255), width=max(2, int(S * 0.008)))
    return im.resize((size, size), Image.LANCZOS)
icon(192).save("site/icons/icon-192.png")
icon(512).save("site/icons/icon-512.png")
icon(512, pad=0.1, rounded=False).save("site/icons/maskable-512.png")
icon(180, rounded=False).convert("RGB").save("site/icons/apple-touch-icon.png")
print("icons ok")
