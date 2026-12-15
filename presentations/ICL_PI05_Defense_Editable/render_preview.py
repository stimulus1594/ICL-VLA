from pathlib import Path
import hashlib
import json
import pymupdf
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "preview"
OUT.mkdir(exist_ok=True)
pdf = ROOT / "ICL_PI05_Defense_Editable.pdf"
doc = pymupdf.open(pdf)
assert len(doc) == 20
images = []
for i, page in enumerate(doc):
    pix = page.get_pixmap(matrix=pymupdf.Matrix(1600 / page.rect.width, 1600 / page.rect.width), alpha=False)
    f = OUT / f"slide_{i+1:02d}.png"
    pix.save(f)
    images.append(f)
font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22)
for batch in range(5):
    sheet = Image.new("RGB", (1640, 980), "#E8EDF3")
    draw = ImageDraw.Draw(sheet)
    for j in range(4):
        i = batch * 4 + j
        with Image.open(images[i]) as original:
            im = original.convert("RGB").resize((800, 450), Image.Resampling.LANCZOS)
        x, y = 10 + (j % 2) * 820, 35 + (j // 2) * 490
        sheet.paste(im, (x, y))
        draw.text((x, y-30), f"Slide {i+1:02d}", font=font, fill="#003F8F")
    sheet.save(OUT / f"contact_{batch+1:02d}.png")
overview = Image.new("RGB", (2400, 1500), "#E8EDF3")
draw = ImageDraw.Draw(overview)
for i, f in enumerate(images):
    with Image.open(f) as original:
        im = original.convert("RGB").resize((480, 270), Image.Resampling.LANCZOS)
    x, y = (i % 5) * 480, (i // 5) * 375 + 45
    overview.paste(im, (x, y))
    draw.text((x+12, y-32), f"Slide {i+1:02d}", font=font, fill="#003F8F")
overview.save(ROOT / "overview.png")
manifest = {"pdf_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(), "pages": []}
for i, f in enumerate(images):
    manifest["pages"].append({"slide": i+1, "path": str(f), "sha256": hashlib.sha256(f.read_bytes()).hexdigest()})
(ROOT / "preview_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
print("Final PDF rendered: 20 pages, 5 contact sheets, overview, and hash manifest.")
