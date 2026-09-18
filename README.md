# Blood Glucose Forecasting with Neural Networks

[简体中文](README.zh-CN.md) · Neural Networks and Deep Learning course group project

## Project at a glance

The group compared sequence models for one-hour-ahead blood glucose prediction from multivariate time-series windows. The course materials cover an LSTM baseline, convolutional variants, backward feature elimination, and a lightweight Transformer encoder. This is a course benchmark, not a clinical decision tool.

## My contribution

The [group report](reports/group-report.pdf) identifies Zhengyang Wang as team leader and assigns my presentation section to the Transformer model. That section describes a 19-step, eight-feature input window, a two-layer encoder, and sequence-to-one regression. The report and [final presentation](slides/group-final-12-19.pptx) remain the evidence for those statements; other models are group contributions.

## Files and results

- [Selected source scripts](src/) and [prediction CSVs](results/) come from the original course upload. The scripts' hard-coded personal data path was replaced with the optional `GLUCOSE_DATA_DIR` environment variable; model logic was not changed.
- The original checkpoints and additional files remain at the repository root. The selected presentation is the dated 12/19 version (29 slides); an older 27-slide copy remains at the root.
- Reported model comparisons belong to the course report. Prediction CSVs are outputs, not ground-truth evaluation labels.

## Reproduction boundary

The scripts expect `train.csv`; it was not present in the repository snapshot. By default they look for data in the repository root; set `GLUCOSE_DATA_DIR` to another data directory if needed. The existing `test.csv` and `sample_submission.csv` alone do not permit retraining or independent score calculation. PyTorch, pandas, scikit-learn, NumPy, and tqdm are used by the scripts. No metric is presented here as independently replayed.

## Limits

The available course artifacts do not establish clinical validity, external-cohort generalization, or deployment safety. Group-member details inside the original submitted slides and report have been retained as course artifacts.
