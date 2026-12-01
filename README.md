**An Experiment You Can Defend: reproducible ML with MLflow**
A tracked model-selection pipeline on the Titanic dataset. Three models are compared with repeated stratified CV, the champion is chosen by a rule written before seeing results, and any run can be rebuilt from its tracked metadata to verify the metrics match.

**0.883
Hold-out ROC-AUC of the champion (logistic regression)**
**5 × 3
Repeated stratified CV, so every model gets a mean and a std**
**4.7 ms
scikit-learn training time, vs 115 ms for the same model in PyTorch (CPU)**
Every run logs parameters, metrics, library versions, git commit and a SHA-256 fingerprint of the dataset.
Leak-free pipeline: preprocessing lives inside the sklearn Pipeline; the hold-out set is never used for selection.
Champion registered in the MLflow Model Registry under a champion alias.
CPU hardware evaluation with an inference batch-size test and cost estimate. GPU comparison is planned.
Python
scikit-learn
MLflow
PyTorch
pandas
