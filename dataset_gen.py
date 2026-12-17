import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager

LETTERS = [chr(i) for i in range(ord('A'), ord('Z') + 1)]
WIDTH  = 20
HEIGHT = 20

FONTS = [
    'Arial', 'Helvetica', 'Helvetica Neue', 'Verdana', 'Tahoma',
    'Trebuchet MS', 'Geneva', 'Lucida Grande', 'Avenir', 'Gill Sans',
    'PT Sans', 'Seravek', 'Microsoft Sans Serif', 'Times New Roman',
    'Times', 'Georgia', 'Baskerville', 'Palatino', 'Charter', 
    'Iowan Old Style', 'Athelas', 'Marion', 'PT Serif',
    'PT Serif Caption', 'Courier', 'Courier New', 'Menlo', 'Monaco',
    'DejaVu Sans Mono', 'Andale Mono', 'Optima', 'Galvji',
    'American Typewriter', 'Rockwell', 'Superclarendon',
    'Academy Engraved LET', 'Copperplate', 'Impact'
]

def _build_font_paths() -> dict:
    paths = {}
    for entry in font_manager.fontManager.ttflist:
        if entry.name in FONTS and entry.name not in paths:
            try:
                ImageFont.truetype(entry.fname, 18)
                paths[entry.name] = entry.fname
            except (IOError, OSError):
                pass
    return paths

_FONT_PATHS = _build_font_paths()


def _get_font(font_name: str, size: int = 18) -> ImageFont.ImageFont:
    path = _FONT_PATHS.get(font_name)
    if path:
        try:
            return ImageFont.truetype(path, size)
        except (IOError, OSError):
            pass
    return ImageFont.load_default()


def render_letter(letter: str, font: ImageFont.ImageFont) -> np.ndarray:
    img  = Image.new('L', (WIDTH, HEIGHT), color=0)
    draw = ImageDraw.Draw(img)
    bbox = draw.textbbox((0, 0), letter, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (WIDTH - w) // 2 - bbox[0]
    y = (HEIGHT - h) // 2 - bbox[1]
    draw.text((x, y), letter, fill=255, font=font)
    return (np.array(img) > 127).astype(np.float32).flatten()


def generate_dataset(output_path: str = 'dataset.csv', fonts: list = None) -> pd.DataFrame:
    selected = fonts if fonts is not None else FONTS
    rows = []
    for font_name in selected:
        font = _get_font(font_name)
        for letter in LETTERS:
            rows.append(list(render_letter(letter, font)) + [font_name, letter])

    cols = [f'p{i}' for i in range(WIDTH * HEIGHT)] + ['font', 'label']
    df   = pd.DataFrame(rows, columns=cols)
    df.to_csv(output_path, index=False)
    return df


