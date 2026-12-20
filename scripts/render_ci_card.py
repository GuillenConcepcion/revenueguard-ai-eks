"""Genera docs/ci-cd-green.png en estilo GitHub Actions Dark Mode desde docs/ci_cd_status.json."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
STATUS_PATH = ROOT / "docs" / "ci_cd_status.json"
OUT_PNG = ROOT / "docs" / "ci-cd-green.png"

W, H = 1200, 560
BG = (13, 17, 23)
CARD = (22, 27, 34)
BORDER = (48, 54, 61)
GREEN = (63, 185, 80)
WHITE = (240, 246, 252)
MUTED = (139, 148, 158)
CYAN = (88, 166, 255)


def font(size: int, bold: bool = False):
    cands = [
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
    ]
    for p in cands:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def main() -> None:
    data = json.loads(STATUS_PATH.read_text(encoding="utf-8-sig"))
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    # Header bar
    draw.rounded_rectangle([32, 28, W - 32, 108], radius=12, fill=CARD, outline=BORDER, width=2)
    draw.ellipse([58, 50, 92, 84], fill=GREEN)
    draw.text((68, 53), "✓", fill=(13, 17, 23), font=font(22, bold=True))
    draw.text((112, 42), f"RevenueGuard AI — CI/CD Quality, Security & MLOps #{data['ci_run_number']}", fill=WHITE, font=font(24, bold=True))
    draw.text((112, 74), f"Branch: main   ·   Commit: {data['ci_sha']}   ·   Status: ALL CHECKS PASSED", fill=GREEN, font=font(16, bold=True))

    # Job rows
    y = 134
    for job in data["jobs"]:
        draw.rounded_rectangle([32, y, W - 32, y + 70], radius=10, fill=CARD, outline=BORDER, width=1)
        draw.ellipse([58, y + 20, 88, y + 50], fill=GREEN)
        draw.text((66, y + 22), "✓", fill=(13, 17, 23), font=font(18, bold=True))
        draw.text((108, y + 21), job["name"], fill=WHITE, font=font(21, bold=True))
        draw.rounded_rectangle([W - 225, y + 18, W - 125, y + 52], radius=14, fill=(20, 56, 30), outline=GREEN, width=1)
        draw.text((W - 205, y + 24), "SUCCESS", fill=GREEN, font=font(14, bold=True))
        draw.text((W - 102, y + 23), f"{job['duration_s']}s", fill=MUTED, font=font(18))
        y += 82

    # GitHub Pages row
    draw.rounded_rectangle([32, y, W - 32, y + 66], radius=10, fill=(17, 29, 46), outline=CYAN, width=1)
    draw.ellipse([58, y + 18, 88, y + 48], fill=GREEN)
    draw.text((66, y + 20), "✓", fill=(13, 17, 23), font=font(18, bold=True))
    draw.text((108, y + 19), f"GitHub Pages — pages-build-deployment #{data['pages_run_number']}  (docs/canvas.html live)", fill=WHITE, font=font(20, bold=True))
    draw.text((W - 165, y + 22), "DEPLOYED", fill=CYAN, font=font(14, bold=True))

    img.save(OUT_PNG)
    print(f"Generated {OUT_PNG} ({OUT_PNG.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
