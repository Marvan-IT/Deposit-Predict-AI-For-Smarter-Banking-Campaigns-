# Deposit Predict

Predicts whether a bank client will subscribe to a term deposit after a direct-marketing
call, using the UCI Bank Marketing dataset. An XGBoost classifier is trained by a single
script and served through a small Streamlit form.

## Dataset

Source: [Bank Marketing, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/222/bank+marketing)
(Moro, Rita and Cortez, 2014). This project uses the `bank-additional-full` variant:
41,188 client records from a Portuguese bank's phone campaigns between May 2008 and
November 2010, with 20 input attributes and a yes/no target (`y`).

The `duration` attribute (length of the last call, in seconds) has been removed. The
dataset documentation notes that duration is not known before a call is made and that
`duration = 0` implies `y = no`, so keeping it would leak the outcome into the features.
That leaves 19 predictors:

| Group | Columns |
| --- | --- |
| Client | `age`, `job`, `marital`, `education`, `default`, `housing`, `loan` |
| Contact | `contact`, `month`, `day_of_week`, `campaign`, `pdays`, `previous`, `poutcome` |
| Economic context | `emp.var.rate`, `cons.price.idx`, `cons.conf.idx`, `euribor3m`, `nr.employed` |

The classes are imbalanced: 4,640 positives against 36,548 negatives, an 11.27%
positive rate. A model that always predicts "no" is therefore 88.7% accurate, which is
the bar any reported accuracy has to be read against.

Files in this repository:

- `data_encoded.pkl` — the full label-encoded training matrix (41,188 rows x 20 integer
  columns, target included). Categorical columns hold `LabelEncoder` codes; the five
  economic indicators were cast to integers, so `euribor3m` for example takes values 0 to 5
  rather than its original decimal range.
- `le1.pkl` — the fitted `LabelEncoder` for the target (`no` -> 0, `yes` -> 1).
- `le2.pkl` — a dictionary of fitted `LabelEncoder`s, one per categorical column, used by
  the app to encode form inputs exactly as the training data was encoded.

## How to run

```
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

`train_model.py` rebuilds `xgb.pkl` and `metrics.json` from `data_encoded.pkl` in under a
minute on a laptop. A trained `xgb.pkl` is already tracked in the repository, so the
training step can be skipped if you only want to try the app.

## Model and results

`train_model.py` holds out a stratified 20% test split (8,238 rows; 32,950 for training,
`random_state=42`) and fits an `XGBClassifier` with:

```
n_estimators=400, max_depth=5, learning_rate=0.05,
subsample=0.9, colsample_bytree=0.9,
scale_pos_weight=7.8766  (negatives / positives in the training split)
```

`scale_pos_weight` up-weights the minority class so the model is pushed towards finding
subscribers rather than towards raw accuracy. Test-set results, copied from
`metrics.json`:

| Metric | Value |
| --- | --- |
| ROC-AUC | 0.8017 |
| Average precision (PR-AUC) | 0.4801 |
| Precision, positive class, threshold 0.5 | 0.4008 |
| Recall, positive class, threshold 0.5 | 0.6358 |
| F1, positive class, threshold 0.5 | 0.4917 |
| Accuracy | 0.8519 |
| Majority-class baseline accuracy | 0.8874 |

Confusion matrix on the test split (rows: actual, columns: predicted):

|  | Predicted no | Predicted yes |
| --- | --- | --- |
| Actual no | 6,428 | 882 |
| Actual yes | 338 | 590 |

Accuracy is lower than the majority-class baseline, and that is the intended trade.
With an 11% positive rate, accuracy mostly measures how often the model says "no". What a
campaign team needs is to reach as many real subscribers as possible with a limited
number of calls, which is a ranking and recall problem: ROC-AUC (0.80) says how well the
model orders likely subscribers above non-subscribers, and recall (0.64 at the default
threshold) says it identifies about two thirds of the people who would actually
subscribe, at the cost of roughly 1.5 false alarms per hit. The threshold can be moved
in either direction depending on call capacity; the probabilities the app displays make
that possible.

Top features by gain, from `metrics.json`:

| Feature | Gain |
| --- | --- |
| `nr.employed` | 274.08 |
| `euribor3m` | 106.75 |
| `emp.var.rate` | 58.03 |
| `cons.conf.idx` | 45.72 |
| `pdays` | 31.38 |
| `poutcome` | 24.22 |
| `contact` | 20.94 |
| `month` | 18.96 |
| `default` | 17.05 |
| `cons.price.idx` | 14.52 |

The macro-economic indicators dominate, which is consistent with the dataset's
2008-2010 window: subscription rates moved with the wider economy more than with any
individual client attribute.

## App

`app.py` is a Streamlit page with a sidebar form. It asks for:

- Numeric fields: age, number of contacts in this campaign, days since last contact
  (999 if never), number of previous contacts, and the five economic indicators
  (bounded to the integer ranges present in `data_encoded.pkl`).
- Categorical fields: job, marital status, education, credit default, housing loan,
  personal loan, contact type, month, day of week and previous campaign outcome, each
  offered as a dropdown of the categories seen in training.

The form values are encoded with `le2.pkl`, reordered to the model's `feature_names_in_`,
and scored. The page shows the input row, the predicted label (subscribe / not
subscribe), and the probability of each outcome. If `xgb.pkl` is missing the page stops
with a message pointing to `python train_model.py`.

## Repository structure

```
Deposit-Predict/
├── app.py               Streamlit form and prediction
├── train_model.py       Trains the model, writes xgb.pkl and metrics.json
├── metrics.json         Test-set metrics from the last training run
├── xgb.pkl              Trained XGBClassifier (about 1 MB)
├── data_encoded.pkl     Label-encoded training matrix, 41,188 x 20
├── le1.pkl              Target LabelEncoder
├── le2.pkl              Dict of per-column LabelEncoders
├── requirements.txt     Pinned dependencies
├── LICENSE              MIT
└── README.md
```

## Limitations

- The originally trained model and its hyperparameters were not preserved; this is a
  reproducible rebuild with a documented configuration. The metrics above describe
  the rebuilt model, not any earlier version.
- Results come from a single stratified hold-out split with no cross-validation or
  hyperparameter search, so they carry the variance of one 8,238-row sample.
- The economic indicators were stored as truncated integers, discarding decimal
  precision that the original dataset has. Retraining from the raw CSV with the
  indicators kept as floats would be a straightforward improvement.
- Categorical variables are label-encoded as arbitrary integers rather than one-hot or
  target encoded. Tree models tolerate this, but it is not ideal for nominal categories
  such as `job`.
- The dataset is ordered by date (2008 to 2010) and the split is random rather than
  temporal, so the reported metrics are optimistic for forecasting future campaigns.

## Author

Muhammed Marvan — [github.com/Marvan-IT](https://github.com/Marvan-IT)
