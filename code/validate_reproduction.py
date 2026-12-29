"""Validate the quick reproduction in an extracted copy of the supplementary archive."""
from pathlib import Path
import re
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
keys = ('1', '2', 'S1', 'S2', 'S3')

def same_png(a, b):
    with Image.open(a) as ia, Image.open(b) as ib:
        if ia.size != ib.size or ia.mode != ib.mode or ia.info.get('dpi') != ib.info.get('dpi'):
            return False
        return ImageChops.difference(ia.convert('RGBA'), ib.convert('RGBA')).getbbox(alpha_only=False) is None

assert (ROOT / 'data' / 'main.csv').read_bytes() == (ROOT / 'reference_outputs' / 'main.csv').read_bytes(), 'main.csv changed'
for key in keys:
    for ext in ('png', 'pdf', 'svg'):
        f = ROOT / 'figures' / ('Fig' + key + '.' + ext)
        assert f.exists() and f.stat().st_size > 0, f
    assert same_png(ROOT / 'figures' / ('Fig' + key + '.png'), ROOT / 'reference_outputs' / ('Fig' + key + '.png')), key
    assert (ROOT / 'figures' / ('Fig' + key + '.svg')).read_text('utf8').lstrip().startswith('<?xml'), key
    assert (ROOT / 'figures' / ('Fig' + key + '.pdf')).read_bytes().startswith(b'%PDF-'), key
print('OK: main.csv and all five PNGs match reference outputs; 15 figure files are present and readable.')
