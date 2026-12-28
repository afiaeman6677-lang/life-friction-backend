# Model card: v2-202612070734

Datasets: friction = {'file': 'Student-Productivity-data.csv', 'rows': 20000}; productivity / focus = {'file': 'survey_responses.csv', 'rows': 200}.
Packages: {'scikit-learn': '1.9.1', 'xgboost': '3.2.0', 'shap': '0.51.0', 'numpy': '2.4.6', 'pandas': '3.1.1'}.

## Friction classifier (XGBoost, 4 classes)
- Labels are **weak labels** from expert rule set `1.0-draft` (training/labeling.py) applied to
  the Kaggle dataset, pending psychologist validation. Accuracy measures agreement with the rules.
- Rule coverage: 2910 of 20000 rows; {'Fatigue': 1855, 'Cognitive Overload': 704, 'Distraction': 259, 'Low Motivation': 92}
- Test macro-F1: **0.8124** (Logistic Regression baseline
  0.788). Target NFR-ML1 >= 0.80.
- Why not the survey: the 194 students' self-reported friction (Q15) could not be predicted
  from the check-in answers: XGBoost 0.2422 / Logistic Regression 0.2466 macro-F1 (repeated 5x5 CV, chance = 0.25). Students in every friction group reported similar sleep,
  stress, workload, progress and mood. Planned fix: collect an optional daily "what got in your way?"
  answer in the app and retrain on those real labels.

## Productivity (Random Forest 1)
- Data: LifeFriction student survey, labels = students' own ratings (Q16 / Q17). Classes {'Low': 50, 'Medium': 131, 'High': 15}; split {'train': 156, 'test': 40, 'seed': 42}.
- Cross-validated macro-F1 (train split, 5x5): **0.4905 ± 0.1114**
  (Logistic Regression on the same folds: 0.4386).
- Locked test: accuracy 0.7, macro-F1 **0.4716**, recall per class {'Low': 0.6, 'Medium': 0.8148, 'High': 0.0}.
- Baselines on the same test split: majority class macro-F1 0.2687 (accuracy 0.675),
  Logistic Regression macro-F1 0.3069.
- Most important inputs: mood, sleep_hours, stress, progress.

## Focus (Random Forest 2)
- Data: LifeFriction student survey, labels = students' own ratings (Q16 / Q17). Classes {'Low': 32, 'Medium': 143, 'High': 21}; split {'train': 156, 'test': 40, 'seed': 42}.
- Cross-validated macro-F1 (train split, 5x5): **0.3708 ± 0.0993**
  (Logistic Regression on the same folds: 0.4119).
- Locked test: accuracy 0.45, macro-F1 **0.4313**, recall per class {'Low': 1.0, 'Medium': 0.3103, 'High': 0.5}.
- Baselines on the same test split: majority class macro-F1 0.2802 (accuracy 0.725),
  Logistic Regression macro-F1 0.5042.
- Most important inputs: mood, progress, stress, sleep_hours.

## Inputs
Friction model: sleep_hours, stress, workload, progress. Random Forests: the same + mood + one-hot
friction (XGBoost's prediction, exactly as at inference). See feature_schema.json and metrics.json.

## Limitations
- ~200 survey responses from one university, answered as "a normal day" while the app predicts each day;
  scores will improve once real daily check-ins (with consent) are used for retraining.
- High productivity / focus are rare in the survey (about 8-11%), so their recall is the least reliable.
- SRS targets NFR-ML2 (accuracy >= 0.75, recall >= 0.65) are not met at this data size; report as is.
