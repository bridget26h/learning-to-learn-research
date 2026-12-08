
"""
Clean and validate human responses

- Keep only complete 108 trial sessions
- Check duplicates and missing values
- Flag unusually fast, resumed, and tab-hidden sessions
- Exclude known test participants
- Save cleaned data without modifying the raw CSV
"""

import argparse
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / 'data/raw/responses_final.csv'
OUT = ROOT / 'data/processed'
EXCLUSIONS = ROOT / 'data/raw/exclude_ids.txt'

N_TRIALS = 108


def load_data():
    df = pd.read_csv(RAW)
    print('Raw responses:', len(df))
    print('Participants:', df['participant_id'].nunique())
    return df


def check_sessions(df):
    reports = []

    for pid, data in df.groupby('participant_id'):
        trials = set(data['trial_number'].dropna())

        complete = (
            len(data) == N_TRIALS
            and trials == set(range(N_TRIALS))
        )

        scored = data[data['trial_kind'] != 'calibration']

        # Total recorded response time, in minutes
        rt = pd.to_numeric(data['rt_ms'], errors='coerce')
        duration = rt.sum(min_count=1) / 60000

        reports.append({
            'participant_id': pid,
            'group': data['group'].iloc[0],
            'n_trials': len(data),
            'complete': complete,
            'duplicate_trials': data['trial_number'].duplicated().sum(),
            'missing_accuracy': scored['correct'].isna().sum(),
            'group_consistent': data['group'].nunique() == 1,
            'duration_min': duration,
            'resumed': data['resumed'].astype(str).str.lower().eq('true').any(),
            'tab_hidden': data['tab_hidden'].astype(str).str.lower().eq('true').sum()
        })

    return pd.DataFrame(reports)


def clean_data(df, quality, exclude_resumed=False, max_tab_switches=None):
    # Keep complete sessions with valid accuracy labels
    valid = quality[
        quality['complete']
        & (quality['duplicate_trials'] == 0)
        & (quality['missing_accuracy'] == 0)
        & quality['group_consistent']
    ]

    # Optional robustness checks (off by default)
    if exclude_resumed:
        valid = valid[~valid['resumed']]
    if max_tab_switches is not None:
        valid = valid[valid['tab_hidden'] <= max_tab_switches]

    # Optional list of known development/test participants
    excluded_ids = set()

    if EXCLUSIONS.exists():
        excluded_ids = {
            line.strip()
            for line in EXCLUSIONS.read_text().splitlines()
            if line.strip() and not line.startswith('#')
        }

    valid_ids = set(valid['participant_id']) - excluded_ids

    clean = df[df['participant_id'].isin(valid_ids)].copy()
    clean = clean.sort_values(['participant_id', 'trial_number'])

    return clean, excluded_ids


def main(exclude_resumed=False, max_tab_switches=None):
    OUT.mkdir(parents=True, exist_ok=True)

    df = load_data()
    quality = check_sessions(df)
    clean, excluded_ids = clean_data(df, quality, exclude_resumed, max_tab_switches)

    quality.to_csv(OUT / 'participant_quality.csv', index=False)
    clean.to_csv(OUT / 'clean_responses.csv', index=False)

    print('\nData quality:')
    print('Complete sessions:', int(quality['complete'].sum()))
    print('Incomplete sessions:', int((~quality['complete']).sum()))
    print('Duplicate trials:', int(quality['duplicate_trials'].sum()))
    print('Missing graded accuracy:', int(quality['missing_accuracy'].sum()))
    print('Resumed sessions:', int(quality['resumed'].sum()))
    print('Sessions with tab switches:', int((quality['tab_hidden'] > 0).sum()))

    print('\nRecorded duration (minutes):')
    print(quality['duration_min'].describe().round(2))

    print('\nKnown test participants excluded:', len(excluded_ids))
    print('Final participants:', clean['participant_id'].nunique())
    print('Final responses:', len(clean))

    print('\nParticipants by group:')
    print(clean.groupby('group')['participant_id'].nunique())

    print('\nSaved cleaned data to:', OUT / 'clean_responses.csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--exclude-resumed', action='store_true')   # optional
    parser.add_argument('--max-tab-switches', type=int)             # optional
    args = parser.parse_args()
    main(args.exclude_resumed, args.max_tab_switches)
