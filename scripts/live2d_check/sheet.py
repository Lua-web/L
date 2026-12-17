import sys, math
from PIL import Image, ImageDraw, ImageFont
out, cols, scale = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]); files = sys.argv[4:]
font = ImageFont.truetype('/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc', 22)
ims = [Image.open(f).convert('RGB') for f in files]
w, h = int(ims[0].width * scale), int(ims[0].height * scale)
rows = math.ceil(len(ims) / cols)
sheet = Image.new('RGB', (cols * w, rows * (h + 30)), 'white'); d = ImageDraw.Draw(sheet)
for i, (f, im) in enumerate(zip(files, ims)):
    x, y = (i % cols) * w, (i // cols) * (h + 30)
    sheet.paste(im.resize((w, h), Image.LANCZOS), (x, y + 30))
    d.text((x + 6, y + 3), f.rsplit('/', 1)[-1][:-4], fill='black', font=font)
    d.rectangle([x, y, x + w - 1, y + h + 29], outline=(200, 200, 200))
sheet.save(out); print(out, sheet.size)
