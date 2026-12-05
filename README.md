# Learning to Learn: The Double-Edged Sword of Prior Knowledge

Computational models for our 9.660 final project. The models play the same sessions people played in the game ([game repo](https://github.com/bridget26h/learning-to-learn)).

## The four models we tested
| Model | What carries over between rules | Free parameters |
|---|---|---|
| independent | nothing | ε |
| feature-transfer | which dimensions (color / shape / pattern) rules used | ε, wDim |
| operator-transfer | AND vs. OR | ε, wOp |
| joint | both | ε, wOp, wDim |

- **Prior:** a recursive concept generator (`model/concept.wppl`).
  - Each node is an operator (AND/OR, with two children) with probability 0.5, otherwise a feature. A feature picks a dimension, then one of its 4 values.
  - Max depth = 2, with root depth = 0; up to 3 operators
  - Simpler rules get higher prior
- Update equations for the generator's probabilites for the next rule: 
  - `θ.and = (0.5 + wOp·nAND) / (1 + wOp·(nAND + nOR))`
  - `θ.dim_k = (1/3 + wDim·nDim_k) / (1 + wDim·Σ nDim)`
- **Likelihood:** P(data|rule) = 1 if the example matches a rule, and P(data|rule) = 0 if the example does not agree with the rule
- **Choice:** sample one rule from the posterior
- Note: to account for human mistakes, we added an ε value. 
  - For 4 choices: `P(click j) = (1 − ε)·P_choose(j) + ε·(1 − P_choose(j))/3`. 
  - For yes/no: `(1 − ε)·P(answer) + ε·(1 − P(answer))`.

- **Speed-up table:** `model/build_table.py` enumerates all 180,012 possible grammar representations of rules once. After merging trees that pick the same choices,  we have 11,195 rows in a table to speed up calculations. 

## Setup
- Node 18+ and Python 3 with `numpy`, `pandas`, `matplotlib`.
- In the repo root:

```bash
npm install                      
python3 model/build_table.py data/rule_table.json
```