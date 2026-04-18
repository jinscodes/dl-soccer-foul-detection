"""
build_manifest.py — Merge relational dataset CSVs into training_manifest.csv
=============================================================================
Reads the integer-encoded dataset.csv and its companion lookup tables, joins
them into a single human-readable dataframe, and writes data/training_manifest.csv.

Special handling
─────────────────
  • foul_type 0 = Pushing  (covers "Hitting" per foul_type.csv description)
  • is_penalitybox typo     → renamed to is_penalty_box
  • is_penalty_box encoding : 0 = Yes (True), 1 = No (False)
  • referee_decision        : "No Foul" normalised to "No-Foul"
  • Duplicate video_ids     : suffixed a/b/c to ensure uniqueness
  • Timestamps (MM:SS)      : converted to float seconds
  • Playlist params (&list=): stripped from YouTube URLs

Usage
──────
  python scripts/build_manifest.py
  python scripts/build_manifest.py --dataset-dir data/dataset --output data/training_manifest.csv
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# Unified label taxonomy (IDs used by processor.py / model)
# ─────────────────────────────────────────────────────────────────────────────

FOUL_TYPE_IDS: dict[str, int] = {
    'Pushing':  0,   # includes Hitting (upper-body contact)
    'Tackling': 1,
    'Handling': 2,
    'Holding':  3,
}

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def mm_ss_to_seconds(ts: str) -> float:
    """Convert 'MM:SS' or 'H:MM:SS' timestamp string to float seconds."""
    parts = str(ts).strip().split(':')
    try:
        if len(parts) == 2:
            return int(parts[0]) * 60 + float(parts[1])
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    except ValueError:
        pass
    return float(ts)   # already numeric


def strip_playlist_params(url: str) -> str:
    """Remove &list=... and &index=... query params from YouTube URLs."""
    return re.sub(r'[&?](list|index)=[^&]*', '', str(url)).rstrip('?&')


def _build_lookup(df: pd.DataFrame, id_col: str = 'Compressed ID',
                  label_col: str = 'Original Label') -> dict[str, str]:
    """Return {compressed_id_str: original_label} dict."""
    return dict(zip(df[id_col].astype(str), df[label_col].astype(str)))


def _deduplicate_ids(df: pd.DataFrame) -> pd.DataFrame:
    """Append a/b/c/... suffix to any repeated video_id values."""
    counts: dict[str, int] = {}
    new_ids = []
    for vid in df['video_id']:
        if vid not in counts:
            counts[vid] = 0
            new_ids.append(vid)
        else:
            counts[vid] += 1
            suffix = chr(ord('a') + counts[vid] - 1)
            new_ids.append(f'{vid}{suffix}')
            # Also rename the first occurrence retroactively
            if counts[vid] == 1:
                first_pos = next(i for i, v in enumerate(new_ids[:-1]) if v == vid)
                new_ids[first_pos] = f'{vid}a'
    df = df.copy()
    df['video_id'] = new_ids
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Core merge logic
# ─────────────────────────────────────────────────────────────────────────────

def build_manifest(dataset_dir: str, output_path: str) -> pd.DataFrame:
    ddir = Path(dataset_dir)
    out  = Path(output_path)

    # ── Load everything into memory (trivially small; 48 GB available) ─────
    df         = pd.read_csv(ddir / 'dataset.csv',          dtype=str)
    foul_lut   = pd.read_csv(ddir / 'foul_type.csv',        dtype=str)
    angle_lut  = pd.read_csv(ddir / 'camera_angle.csv',     dtype=str)
    card_lut   = pd.read_csv(ddir / 'card.csv',             dtype=str)
    dec_lut    = pd.read_csv(ddir / 'referee_decision.csv', dtype=str)
    penalty_lut= pd.read_csv(ddir / 'is_penalty_box.csv',  dtype=str)

    # ── Fix column name typo ────────────────────────────────────────────────
    if 'is_penalitybox' in df.columns:
        df = df.rename(columns={'is_penalitybox': 'is_penalty_box'})

    # ── Build lookup dicts ──────────────────────────────────────────────────
    foul_map    = _build_lookup(foul_lut)
    angle_map   = _build_lookup(angle_lut)
    card_map    = _build_lookup(card_lut)
    dec_map     = _build_lookup(dec_lut)
    # is_penalty_box: 0=Yes(True), 1=No(False)  ← inverted encoding in source
    penalty_map = {'0': True, '1': False}

    # ── Map integer columns → human-readable strings ────────────────────────
    df['foul_type']        = df['foul_type'].map(foul_map)
    df['camera_angle']     = df['camera_angle'].map(angle_map)
    df['card']             = df['card'].map(card_map)
    df['referee_decision'] = df['referee_decision'].map(dec_map)
    df['is_penalty_box']   = df['is_penalty_box'].map(penalty_map)

    # ── Normalise referee_decision: "No Foul" → "No-Foul" ──────────────────
    df['referee_decision'] = (df['referee_decision']
                              .str.replace('No Foul', 'No-Foul', regex=False))

    # ── Add numeric foul_type_id for processor / model ──────────────────────
    df['foul_type_id'] = df['foul_type'].map(FOUL_TYPE_IDS).astype('Int64')

    # ── Convert MM:SS timestamps to seconds ─────────────────────────────────
    df['start_t'] = df['start_t'].apply(mm_ss_to_seconds)
    df['end_t']   = df['end_t'].apply(mm_ss_to_seconds)

    # ── Strip playlist/index params from YouTube URLs ───────────────────────
    df['url'] = df['url'].apply(strip_playlist_params)

    # ── Fix duplicate video_ids ──────────────────────────────────────────────
    n_dupes = df['video_id'].duplicated().sum()
    if n_dupes:
        df = _deduplicate_ids(df)

    # ── Final column order ───────────────────────────────────────────────────
    cols = [
        'video_id', 'url',
        'foul_type', 'foul_type_id',
        'start_t', 'end_t',
        'attacking_team', 'defending_team',
        'referee_decision', 'camera_angle',
        'contact_point', 'card',
        'is_penalty_box', 'Issue',
    ]
    # Keep any extra columns the user might add later
    extra = [c for c in df.columns if c not in cols]
    df = df[cols + extra]

    # ── Save ─────────────────────────────────────────────────────────────────
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Validation report
# ─────────────────────────────────────────────────────────────────────────────

def validate(df: pd.DataFrame, output_path: str) -> bool:
    sep = '─' * 52
    print(f'\n{sep}')
    print(f'  training_manifest.csv  —  validation report')
    print(sep)

    print(f'\n  Total clips : {len(df)}')

    # Foul type breakdown
    print(f'\n  Foul type distribution:')
    for ft, cnt in df['foul_type'].value_counts().items():
        fid = FOUL_TYPE_IDS.get(ft, '?')
        bar = '█' * cnt
        print(f'    [{fid}] {ft:<12} {cnt:>3}  {bar}')

    training_mask = df['foul_type'].isin(['Pushing', 'Tackling'])
    n_train = training_mask.sum()
    n_push  = (df['foul_type'] == 'Pushing').sum()
    n_tack  = (df['foul_type'] == 'Tackling').sum()
    print(f'\n  Training-eligible (Pushing + Tackling): {n_train}')
    print(f'    Pushing  : {n_push}  (target ≥ 100, gap: {max(0, 100 - n_push)})')
    print(f'    Tackling : {n_tack}  (target ≥ 100, gap: {max(0, 100 - n_tack)})')

    # Referee decision
    print(f'\n  Referee decision:')
    for dec, cnt in df['referee_decision'].value_counts().items():
        print(f'    {dec:<12} {cnt:>3}')

    # Camera angle
    print(f'\n  Camera angle:')
    for ang, cnt in df['camera_angle'].value_counts().items():
        print(f'    {ang:<12} {cnt:>3}')

    # Penalty box
    pb_true  = df['is_penalty_box'].sum()
    pb_false = (~df['is_penalty_box']).sum()
    print(f'\n  Penalty box:')
    print(f'    In box   : {pb_true}')
    print(f'    Out      : {pb_false}')

    # Duplicate IDs
    dupes = df['video_id'][df['video_id'].duplicated()].tolist()
    print(f'\n  Duplicate video_ids : ', end='')
    if dupes:
        print(f'FAIL  {dupes}')
    else:
        print('OK')

    # Timestamp sanity
    bad_ts = df[df['end_t'] <= df['start_t']]
    print(f'  end_t > start_t check: ', end='')
    if len(bad_ts):
        print(f'FAIL  ({len(bad_ts)} rows with end_t ≤ start_t)')
        print(bad_ts[['video_id', 'start_t', 'end_t']].to_string(index=False))
    else:
        print('OK')

    # Unmapped values
    unmapped_foul = df['foul_type'].isna().sum()
    print(f'  Unmapped foul_type  : ', end='')
    print('OK' if unmapped_foul == 0 else f'FAIL  ({unmapped_foul} NaN rows)')

    print(f'\n  Saved → {output_path}')
    print(sep + '\n')

    ok = (not dupes) and (len(bad_ts) == 0) and (unmapped_foul == 0)
    return ok


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Merge relational dataset CSVs into training_manifest.csv'
    )
    parser.add_argument('--dataset-dir', default='data/dataset',
                        help='Directory containing Sheet 1-*.csv files')
    parser.add_argument('--output', default='data/training_manifest.csv',
                        help='Output path for merged manifest')
    args = parser.parse_args()

    df = build_manifest(args.dataset_dir, args.output)
    ok = validate(df, args.output)
    sys.exit(0 if ok else 1)
