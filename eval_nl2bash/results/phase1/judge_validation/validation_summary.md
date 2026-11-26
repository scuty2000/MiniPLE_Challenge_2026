Accuracy excludes benchmark errors (counted separately); CI = percentile bootstrap, 10,000 resamples, seed 1337.

| set | mode | difficulty | n | correct | accuracy | 95% CI | benchmark errors |
|---|---|---|---:|---:|---:|---|---:|
| gold | embed | all | 300 | 299 | 0.997 | [0.990, 1.000] | 0 |
| gold | embed | 0 | 100 | 100 | 1.000 | [1.000, 1.000] | 0 |
| gold | embed | 1 | 100 | 99 | 0.990 | [0.970, 1.000] | 0 |
| gold | embed | 2 | 100 | 100 | 1.000 | [1.000, 1.000] | 0 |
| gold | embed | all minus revised rows | 295 | 294 | 0.997 | [0.990, 1.000] | 0 |
| gold | tfidf | all | 300 | 299 | 0.997 | [0.990, 1.000] | 0 |
| gold | tfidf | 0 | 100 | 100 | 1.000 | [1.000, 1.000] | 0 |
| gold | tfidf | 1 | 100 | 99 | 0.990 | [0.970, 1.000] | 0 |
| gold | tfidf | 2 | 100 | 100 | 1.000 | [1.000, 1.000] | 0 |
| gold | tfidf | all minus revised rows | 295 | 294 | 0.997 | [0.990, 1.000] | 0 |
| alt | embed | all | 295 | 253 | 0.858 | [0.817, 0.895] | 5 |
| alt | embed | 0 | 99 | 82 | 0.828 | [0.747, 0.899] | 1 |
| alt | embed | 1 | 97 | 84 | 0.866 | [0.794, 0.928] | 3 |
| alt | embed | 2 | 99 | 87 | 0.879 | [0.808, 0.939] | 1 |
| alt | embed | all minus revised rows | 290 | 248 | 0.855 | [0.814, 0.893] | 5 |
| alt | embed | bash2 != bash only | 261 | 220 | 0.843 | [0.797, 0.885] | 5 |
| alt | tfidf | all | 300 | 199 | 0.663 | [0.610, 0.717] | 0 |
| alt | tfidf | 0 | 100 | 57 | 0.570 | [0.470, 0.670] | 0 |
| alt | tfidf | 1 | 100 | 67 | 0.670 | [0.580, 0.760] | 0 |
| alt | tfidf | 2 | 100 | 75 | 0.750 | [0.660, 0.830] | 0 |
| alt | tfidf | all minus revised rows | 295 | 194 | 0.658 | [0.603, 0.712] | 0 |
| alt | tfidf | bash2 != bash only | 266 | 166 | 0.624 | [0.564, 0.684] | 0 |
| rotated | embed | all | 295 | 9 | 0.031 | [0.014, 0.051] | 5 |
| rotated | embed | 0 | 98 | 0 | 0.000 | [0.000, 0.000] | 2 |
| rotated | embed | 1 | 98 | 4 | 0.041 | [0.010, 0.082] | 2 |
| rotated | embed | 2 | 99 | 5 | 0.051 | [0.010, 0.101] | 1 |
| rotated | embed | all minus revised rows | 290 | 9 | 0.031 | [0.014, 0.052] | 5 |
| rotated | tfidf | all | 300 | 2 | 0.007 | [0.000, 0.017] | 0 |
| rotated | tfidf | 0 | 100 | 0 | 0.000 | [0.000, 0.000] | 0 |
| rotated | tfidf | 1 | 100 | 1 | 0.010 | [0.000, 0.030] | 0 |
| rotated | tfidf | 2 | 100 | 1 | 0.010 | [0.000, 0.030] | 0 |
| rotated | tfidf | all minus revised rows | 295 | 2 | 0.007 | [0.000, 0.017] | 0 |
