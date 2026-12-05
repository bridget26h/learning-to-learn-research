"""
Pre-builds every rule the concept generator can make for the prior into a table, which covers
180,012 (= 12 + 12 + 2 x 12 x 12 + 12 + 2 x 300 x 300) trees with up to 3 operators and 4 features.
Two trees that pick out the same objects and same generator choices get merged into one row and
we count the multiplicity

Each row includes:
ext: 64 zeros/ones representing if object i follows the rule 
nAND, nOR: number of AND/OR nodes
dim: # of leaves for each dimension of features [color, shape, pattern]
nFree: feature leaves above the bottom level
nLeaves: total feature leaves
mult: number of trees merged into this row
text: example for rule
"""
import json
import sys

max_depth = 2
names = [['red', 'blue', 'green', 'yellow'], ['circle', 'square', 'triangle', 'diamond'],    
         ['solid', 'striped', 'dotted', 'outline']]
objects = [(c, s, p) for c in range(4) for s in range(4) for p in range(4)] # 64 objects


def add(table, key, count, text):
    """
    add trees with key to the table and keeps track of number of trees per row
    """
    if key not in table:
        table[key] = [0, text]
    table[key][0] += count

    # keep shortest text for this row
    if (len(text), text) < (len(table[key][1]), table[key][1]):
        table[key][1] = text


def make_trees(depth):
    """
    makes the table recursively
    merges all trees starting at this depth. (ext, nAND, nOR, dim, nFree) -> [count, text].
    """
    table = {}
    can_branch = depth < max_depth

    # features
    for d in range(3):
        for v in range(4):
            ext = tuple(int(obj[d] == v) for obj in objects) # 1 if value v for dimension d, else 0
            dim = tuple(int(i == d) for i in range(3)) # one hot vector for the dimension of the feature
            add(table, (ext, 0, 0, dim, int(can_branch)), 1, names[d][v])

    # operators
    if can_branch:
        subtrees = list(make_trees(depth + 1).items())
        for op in ['AND', 'OR']:
            for (ext_a, and_a, or_a, dim_a, free_a), (n_a, text_a) in subtrees:
                for (ext_b, and_b, or_b, dim_b, free_b), (n_b, text_b) in subtrees:
                    # combines two subtrees' 0/1 vectors
                    if op == 'AND':
                        ext = tuple(a & b for a, b in zip(ext_a, ext_b))
                    else:
                        ext = tuple(a | b for a, b in zip(ext_a, ext_b))
                    # get new counts for the new trees (left + right subtree + operator)
                    key = (ext, and_a + and_b + (op == 'AND'), or_a + or_b + (op == 'OR'),
                           tuple(a + b for a, b in zip(dim_a, dim_b)), free_a + free_b)
                    add(table, key, n_a * n_b, f'({text_a} {op} {text_b})') # n_a x n_b = # of pairings of trees 
    return table


def main(path):
    """
    turning the dict into the table and saving it as a json file
    """
    rows = []
    for (ext, n_and, n_or, dim, n_free), (mult, text) in make_trees(0).items():
        rows.append({'ext': list(ext), 'nAND': n_and, 'nOR': n_or, 'dim': list(dim), 'nFree': n_free,
                     'nLeaves': sum(dim), 'mult': mult,
                     'text': text[1:-1] if text.startswith('(') else text})
    rows.sort(key=lambda r: (r['nAND'] + r['nOR'], r['nLeaves'], r['text'])) # puts simpler rules first

    total = sum(r['mult'] for r in rows)
    assert total == 180012, total
    json.dump(rows, open(path, 'w'))
    print(f'{len(rows)} rows covering {total} trees -> {path}')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'data/rule_table.json')
