"""
Extract sentence-level (original, ZH1-corrected) pairs from Falko-format
Excel files into one CSV for grammar-correction evaluation.

Usage:
    python 01_extract_falko.py ../FalkoEssayL2v2 Falko_Dataset_L2.csv
"""
import sys
import re
import glob
import os
import pandas as pd

def get_subcorpus(filename):
    """Extract L1 / L2 from the filename, e.g. dcs001_2007_10_L1v2_3.xlsx -> L1"""
    m = re.search(r'_(L[12])v', filename)
    return m.group(1) if m else "UNKNOWN"

def get_essay_id(path, meta_df):
    """Prefer the meta sheet's transcription-name; fall back to filename stem."""
    try:
        row = meta_df.loc[meta_df['Name'] == 'transcription-name', 'Value']
        if not row.empty:
            return row.iloc[0]
    except Exception:
        pass
    return os.path.splitext(os.path.basename(path))[0]

def process_file(path):
    """Return a list of row-dicts, one per sentence, for a single Falko xlsx file."""
    text_df = pd.read_excel(path, sheet_name='text', header=0)
    try:
        meta_df = pd.read_excel(path, sheet_name='meta', header=0)
    except Exception:
        meta_df = pd.DataFrame(columns=['Name', 'Value'])

    essay_id = get_essay_id(path, meta_df)
    subcorpus = get_subcorpus(os.path.basename(path))

    # Forward-fill the sentence-start marker (e.g. 's1','s2',...) down each row
    # so every token knows which sentence it belongs to.
    if 'ZH1:ZH1S' not in text_df.columns:
        return []  # unexpected sheet shape, skip
    text_df['_sent'] = text_df['ZH1:ZH1S'].ffill()

    rows = []
    for sent_id, group in text_df.groupby('_sent', sort=False):
        original_tokens = group['tok'].dropna().astype(str).tolist()
        corrected_tokens = group['ZH1:ZH1'].dropna().astype(str).tolist()

        original_sentence = ' '.join(original_tokens)
        zh1_corrected_sentence = ' '.join(corrected_tokens)

        # Collect distinct edit types made in this sentence (word-level diffs
        # + verb-specific error types where present)
        diffs = set(group['ZH1:ZH1Diff'].dropna().astype(str).tolist())
        if 'ZHverb:verbfehlertyp_all' in group.columns:
            diffs |= set(('VERB:' + v) for v in group['ZHverb:verbfehlertyp_all'].dropna().astype(str).tolist())
        error_types = sorted(diffs) if diffs else []

        has_reorder = bool({'MOVS', 'MOVT'} & diffs)

        rows.append({
            'essay_id': essay_id,
            'sentence_id': sent_id,
            'original_sentence': original_sentence,
            'ZH1_corrected_sentence': zh1_corrected_sentence,
            'error_types': ';'.join(error_types),
            'has_reorder': has_reorder,
            'subcorpus': subcorpus,
        })
    return rows

def main(folder, out_csv):
    files = sorted(glob.glob(os.path.join(folder, '*.xlsx')))
    print(f"Found {len(files)} xlsx files")
    all_rows = []
    failed = []
    for i, path in enumerate(files, 1):
        try:
            all_rows.extend(process_file(path))
        except Exception as e:
            failed.append((path, str(e)))
        if i % 10 == 0:
            print(f"  processed {i}/{len(files)}")

    out_df = pd.DataFrame(all_rows)
    out_df.to_csv(out_csv, index=False, encoding='utf-8')
    print(f"Wrote {len(out_df)} sentence rows from {len(files)-len(failed)} files to {out_csv}")
    if failed:
        print(f"{len(failed)} file(s) failed:")
        for p, e in failed:
            print(f"  {p}: {e}")

if __name__ == '__main__':
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])
