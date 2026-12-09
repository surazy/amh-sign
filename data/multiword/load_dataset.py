"""Load one split from the extracted dataset in Colab or Kaggle."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def examples(task, split):
    if task not in ('translation', 'motion-practice') or split not in ('train', 'validation', 'test'):
        raise ValueError('Unknown task or split')
    with (ROOT / f'{task}-{split}.jsonl').open(encoding='utf8') as f:
        yield from (json.loads(line) for line in f)


def motion_examples(split):
    with np.load(ROOT / 'amharic-sign-targets.npz', allow_pickle=False) as pack:
        tracks = pack['motion']
        metadata = json.loads(str(pack['metadata']))
    for row in examples('motion-practice', split):
        indices = row['motion_rows']
        assert [metadata[i]['word'] for i in indices] == row['lexical_units']
        segments = tracks[indices].astype('float32')
        yield row, np.nan_to_num(segments), np.isfinite(segments)
