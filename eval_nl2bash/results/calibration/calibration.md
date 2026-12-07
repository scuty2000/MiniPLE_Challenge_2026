# Judge calibration against blind human labels

Decided labels: 100 of 100 sampled units (0 unsure, 0 awaiting adjudication). Metrics are weighted to the population of scored units; 95% stratified-bootstrap CIs.

| judge | agreement | sensitivity | specificity | precision | kappa |
|---|---|---|---|---|---|
| embed | 0.839 [0.774, 0.900] | 0.711 [0.545, 0.900] | 0.872 [0.827, 0.917] | 0.584 [0.409, 0.742] | 0.539 [0.353, 0.708] |
| tfidf | 0.866 [0.800, 0.928] | 0.568 [0.414, 0.753] | 0.942 [0.899, 0.980] | 0.712 [0.468, 0.903] | 0.552 [0.346, 0.748] |

Inter-annotator: luca, simone; Cohen's kappa 0.675 on 100 items.

Per model (embed rows): judge accuracy vs human-estimated accuracy

- control: judge 0.264, human estimate 0.283 (rows 299, labelled units 56)
- curated: judge 0.270, human estimate 0.191 (rows 300, labelled units 56)

Per model (tfidf rows): judge accuracy vs human-estimated accuracy

- control: judge 0.171, human estimate 0.283 (rows 299, labelled units 56)
- curated: judge 0.187, human estimate 0.191 (rows 300, labelled units 56)

Human-estimated accuracy, 95% stratified-bootstrap CIs (secondary, descriptive):

- diff.control-curated: +0.092 [+0.000, +0.193]
- human.control: +0.283 [+0.190, +0.393]
- human.curated: +0.191 [+0.110, +0.274]
