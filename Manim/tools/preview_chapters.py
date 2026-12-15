"""Render only five short chapter previews and their completed-frame PNGs."""

import argparse
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mixup_visuals.chapters import CHAPTERS
from render import PRESETS, render_chapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quality', choices=PRESETS, default='preview')
    args = parser.parse_args()
    width, height, fps = PRESETS[args.quality]
    folder = ROOT / 'reports/chapter_journey'
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    for chapter in CHAPTERS:
        settings = SimpleNamespace(quality=args.quality, silent_preflight=True, still=False)
        movie = render_chapter(chapter.number, settings, width, height, fps)
        target = folder / movie.name
        shutil.copyfile(movie, target)
        shutil.copyfile(movie.with_suffix('.render.json'), target.with_suffix('.render.json'))
        settings.still = True
        image = render_chapter(chapter.number, settings, width, height, fps)
        frame = folder / f'{chapter.key}.png'
        shutil.copyfile(image, frame)
        records.append({'chapter': chapter.number, 'before_scene': chapter.before_scene,
                        'seconds': chapter.seconds, 'preview': str(target), 'frame': str(frame)})
    (folder / 'previews.json').write_text(json.dumps(records, indent=2) + '\n', encoding='utf-8')
    print(folder)


if __name__ == '__main__':
    main()
