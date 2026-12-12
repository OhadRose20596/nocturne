# Session 14 part 2, V6: one picture of the same request of two runs from the explorer export, each whole, at the same pixels per second.
# Usage: .venv/bin/python experiments/session14_trust/timeline_shots.py EXPLORER.html SECONDS_A SECONDS_B OUT_PREFIX   (run A is the first tab; needs Chrome)
import subprocess, sys, tempfile
from pathlib import Path
from PIL import Image

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
LW, RP, MARGIN, WIDE = 176, 14, 32, 4000          # the gutters of lanes.js, the page margin, the window width of the longer run
src, sa, sb, out = Path(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
css = ("<style>main{max-width:none!important;margin:0!important;padding:8px 16px!important}"
       "#runs,#tl-title,#tl-note,.lanes-bar,.lanes-def,#tl~*{display:none!important}</style>")
inj = ("<script>window.addEventListener('load',()=>{const i=+(location.hash.slice(1)||0);"
       "const t=[...document.querySelectorAll('button')].filter(b=>/^V\\d_/.test(b.textContent));"
       "if(t[i])t[i].click();setTimeout(()=>{TL.setView(-1e18,1e18);const c=document.querySelector('canvas').getBoundingClientRect();"
       "document.title='CROP '+Math.round(c.top+scrollY)+' '+Math.round(c.height);},600);});</script>")
tmp = Path(tempfile.mkdtemp()) / "page.html"
tmp.write_text(src.read_text().replace("prefers-color-scheme: dark", "prefers-color-scheme: no-such").replace("</head>", css + "</head>").replace("</body>", inj + "</body>"))
pps = (WIDE - MARGIN - LW - RP) / max(sa, sb)
shots = []
for i, s in enumerate((sa, sb)):
    w = round(s * pps + LW + RP + MARGIN)
    png = Path(f"{out}_{'ab'[i]}.png")
    subprocess.run([CHROME, "--headless=new", "--hide-scrollbars", "--force-device-scale-factor=1", f"--window-size={w},620",
                    "--virtual-time-budget=8000", f"--screenshot={png}", f"file://{tmp}#{i}"], check=True, capture_output=True, timeout=180)
    im = Image.open(png).convert("RGB")
    bg = im.getpixel((im.width - 1, im.height - 1))
    rows = [y for y in range(im.height) if im.crop((0, y, im.width, y + 1)).getextrema() != tuple((c, c) for c in bg)]
    im = im.crop((0, 0, im.width, min(im.height, max(rows) + 12))) if rows else im
    im.save(png)
    shots.append(im)
    print(f"run {'ab'[i]}: {s:.1f} s in a window of {w} px, {pps:.2f} px per second, {png}")
H = sum(im.height for im in shots)
both = Image.new("RGB", (max(im.width for im in shots), H), shots[0].getpixel((shots[0].width - 1, shots[0].height - 1)))
y = 0
for im in shots:
    both.paste(im, (0, y)); y += im.height
both.save(f"{out}_both.png")
print("written", f"{out}_both.png", both.size)
