"""
turns the Supabase CSV data into a list of rules for each participant
- keeps only complete sessions
- skips part 1 calibration trials since those aren't modeled
- objects represented by numbers from 0 to 63
- keeps everyone by default; resumed sessions and tab switches are only flagged
"""
import argparse
import json

import pandas as pd

N_TRIALS = 108 # number of questions per participant in the game
COLORS = ['red', 'blue', 'green', 'yellow']
SHAPES = ['circle', 'square', 'triangle', 'diamond']
PATTERNS = ['solid', 'striped', 'dotted', 'outline']


def obj_index(obj):
    """
    converts object with color, shape, pattern -> 0 to 63
    """
    return COLORS.index(obj['color']) * 16 + SHAPES.index(obj['shape']) * 4 + PATTERNS.index(obj['pattern'])


def is_true(x):
    """
    reading true/false from the csv file
    """
    return str(x).strip().lower() in ('true', 't', '1')


def make_trial(row):
    """
    one csv row converted to a choice or yes/no trial dict
    """
    options = json.loads(row['options']) # converts json list of objects that are options in a trial into python dict
    trial = {'trial_number': int(row['trial_number']), 'trial_in_rule': int(row['trial_in_rule']),
             'kind': row['trial_kind'], 'correct': int(row['correct']),
             'option_tags': json.loads(row['option_tags']) if isinstance(row['option_tags'], str) else None}
    if row['trial_kind'] == 'choice':
        trial['options'] = [obj_index(o) for o in options]
        trial['correct_index'] = int(row['correct_index']) # correct option out of 4 choices
        trial['response'] = int(float(row['response'])) # which of 4 choices was clicked
    else:  # yes/no test trials
        trial['obj'] = obj_index(options[0])
        trial['correct_answer'] = row['correct_answer']
        trial['response'] = str(row['response']).strip().lower()
    return trial


def make_session(pid, d):
    """
    all csv rows of one participant converted to one session dict
    """
    d = d.sort_values('trial_number') # puts the rows in the order the person played them in
    rules = []

    # loops over all the trials in a game session, with trials for each rule and phase grouped together
    for (rule_number, phase), r in d[d.trial_kind != 'calibration'].groupby(['rule_number', 'phase'], sort=False):
        first = r.iloc[0] # info on the rule
        rules.append({'rule_number': int(rule_number), 'phase': phase, 'rule_kind': first['rule_kind'],
                      'rule_text': first['rule'], 'rule_dims': first['rule_dims'],
                      'feature_familiarity': first['feature_familiarity'] if isinstance(first['feature_familiarity'], str) else '',
                      'trials': [make_trial(row) for _, row in r.iterrows()]})
    rules.sort(key=lambda rule: rule['trials'][0]['trial_number']) # sorts in order they were played, so model can learn rules in order
    # left out dim is the dimension held out in training
    # calibration tags are from part 1 for downstream analysis, but not used in the model
    return {'participant_id': pid, 'group': d['group'].iloc[0], 'left_out_dim': d['left_out_dim'].iloc[0],
            'flags': {'resumed': bool(d['resumed'].map(is_true).any()),
                      'tab_hidden_trials': int(d['tab_hidden'].map(is_true).sum())},
            'calibration_tags': [str(x) for x in d[d.trial_kind == 'calibration']['response_tag']],
            'rules': rules}


def main(csv_path, out_path, exclude_resumed=False, max_tab_switches=None):
    # keep IDs of people who completed all trials
    df = pd.read_csv(csv_path).drop_duplicates(subset=['participant_id', 'trial_number']) # reads the response csv 
    n_trials = df.groupby('participant_id')['trial_number'].nunique()
    complete = n_trials[n_trials == N_TRIALS].index
    print(f'participants in file: {len(n_trials)}; complete: {len(complete)}')

    # make session dict for each participant
    sessions = [make_session(pid, d) for pid, d in df[df.participant_id.isin(complete)].groupby('participant_id')]

    # optional exclusions - if people switched tabs or resumed a session, can choose to exclude them from analysis
    print(f'resumed: {sum(s["flags"]["resumed"] for s in sessions)}; '
          f'any tab switch: {sum(s["flags"]["tab_hidden_trials"] > 0 for s in sessions)}')
    if exclude_resumed:
        sessions = [s for s in sessions if not s['flags']['resumed']]
    if max_tab_switches is not None:
        sessions = [s for s in sessions if s['flags']['tab_hidden_trials'] <= max_tab_switches]

    assert all(len(s['rules']) == 13 for s in sessions), 'every session should have 13 rules'
    json.dump(sessions, open(out_path, 'w'))
    print(f'wrote {len(sessions)} sessions to {out_path}; by group:',
          pd.Series([s['group'] for s in sessions]).value_counts().to_dict())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('csv')
    parser.add_argument('out')
    parser.add_argument('--exclude-resumed', action='store_true') # optional
    parser.add_argument('--max-tab-switches', type=int) # optional
    args = parser.parse_args()
    main(args.csv, args.out, args.exclude_resumed, args.max_tab_switches)
