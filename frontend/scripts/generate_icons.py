"""Generate transparent multi-device favicon and app icons from LOGO.png."""

from pathlib import Path
from PIL import Image


def strip_flat_background_if_opaque(rgba: Image.Image) -> Image.Image:
    """Remove flat outer background only if all four image corners are opaque."""
    w, h = rgba.size
    px = rgba.load()
    corners = [px[0, 0], px[w - 1, 0], px[0, h - 1], px[w - 1, h - 1]]
    if any(c[3] <= 20 for c in corners):
        return rgba

    avg_r = sum(c[0] for c in corners) / 4.0
    avg_g = sum(c[1] for c in corners) / 4.0
    avg_b = sum(c[2] for c in corners) / 4.0
    tol = 28.0

    for y in range(h):
        for x in range(w):
            r, g, b, a = px[x, y]
            dist = ((r - avg_r) ** 2 + (g - avg_g) ** 2 + (b - avg_b) ** 2) ** 0.5
            if dist < tol:
                px[x, y] = (r, g, b, 0)
            elif dist < tol + 18.0:
                soft = int(round(((dist - tol) / 18.0) * a))
                px[x, y] = (r, g, b, soft)
    return rgba


def tight_crop_rgba(rgba: Image.Image) -> Image.Image:
    """Crop empty transparent margins cleanly using alpha > 8 threshold."""
    alpha = rgba.getchannel("A")
    mask = alpha.point(lambda v: 255 if v > 8 else 0)
    bbox = mask.getbbox() or rgba.getbbox()
    return rgba.crop(bbox) if bbox else rgba


def render_centered_square(cropped: Image.Image, size: int, pad_ratio: float) -> Image.Image:
    """Render cropped RGBA logo centered inside a transparent square with premultiplied resize."""
    inner_max = max(1, int(round(size * (1.0 - 2.0 * pad_ratio))))
    src_w, src_h = cropped.size
    scale = min(inner_max / src_w, inner_max / src_h)
    target_w = max(1, int(round(src_w * scale)))
    target_h = max(1, int(round(src_h * scale)))

    resized = cropped.convert("RGBa").resize((target_w, target_h), Image.Resampling.LANCZOS).convert("RGBA")
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    offset_x = (size - target_w) // 2
    offset_y = (size - target_h) // 2
    canvas.paste(resized, (offset_x, offset_y), resized)
    return canvas


def main() -> None:
    frontend_dir = Path(__file__).resolve().parent.parent
    src_logo = frontend_dir / "src" / "assets" / "LOGO.png"
    public_dir = frontend_dir / "public"
    backup_dir = frontend_dir / "src" / "assets" / "icons"

    public_dir.mkdir(parents=True, exist_ok=True)
    backup_dir.mkdir(parents=True, exist_ok=True)

    with Image.open(src_logo) as raw:
        rgba = strip_flat_background_if_opaque(raw.convert("RGBA"))
    cropped = tight_crop_rgba(rgba)

    png_specs = [
        ("favicon-16x16.png", 16, 0.08),
        ("favicon-32x32.png", 32, 0.08),
        ("favicon-48x48.png", 48, 0.08),
        ("mstile-150x150.png", 150, 0.08),
        ("apple-touch-icon.png", 180, 0.08),
        ("android-chrome-192x192.png", 192, 0.08),
        ("android-chrome-512x512.png", 512, 0.08),
        ("android-chrome-maskable-512x512.png", 512, 0.18),
    ]

    rendered = {}
    for filename, size, pad in png_specs:
        icon_img = render_centered_square(cropped, size, pad)
        rendered[filename] = icon_img
        for out_dir in (public_dir, backup_dir):
            icon_img.save(out_dir / filename, format="PNG", optimize=True)

    # Multi-size favicon.ico embedding crisp 16x16, 32x32, and 48x48 RGBA frames
    im_16 = rendered["favicon-16x16.png"]
    im_32 = rendered["favicon-32x32.png"]
    im_48 = rendered["favicon-48x48.png"]
    for out_dir in (public_dir, backup_dir):
        im_48.save(
            out_dir / "favicon.ico",
            format="ICO",
            bitmap_format="png",
            sizes=[(16, 16), (32, 32), (48, 48)],
            append_images=[im_16, im_32],
        )

    print(f"Cropped source logo: {src_logo.name} -> {cropped.size}")
    print(f"Generated 9 icon files in {public_dir} and {backup_dir}")


if __name__ == "__main__":
    main()
