# Data

- Iris is loaded from `sklearn.datasets.load_iris()`; no download is required.
- `learning_states.npz` and `learning_history.csv` are provided by the course for Task 4.
- `learning_states.npz` contains `weights` with shape `(301, 2, 3)` and `biases` with shape `(301, 3)`.
- `learning_history.csv` contains 301 rows with `epoch`, `train_accuracy`, and `val_accuracy`.
- The saved states use standardised petal length and petal width in the order `[x3, x4]`.

Do not regenerate these files; they are inputs to the replay extension.
