# Neural network from scratch (NumPy)

A multilayer perceptron with **hand-written backpropagation** — no PyTorch, no
TensorFlow, no scikit-learn — used for both **regression** (MSE) and
**classification** (softmax + cross-entropy), plus a systematic study of the
hyper-parameters that drive training.

The backward pass is verified against **finite-difference numerical gradients**
(`tests/`), for several architectures and activation functions.

> Coursework for the *Data Analysis and Pattern Recognition* module
> (Centrale Lyon, 2026), built from a skeleton provided by the course.
> Function names and code comments are in French; the README is in English.
> The full written report is in French:
> [`report/neural-networks-report-fr.pdf`](report/neural-networks-report-fr.pdf).

## What is implemented

- Forward pass and backpropagation for any number of layers (`nn_scratch/core.py`).
- Activations: sigmoid, tanh, ReLU, linear, softmax. Costs: MSE, cross-entropy.
- Weight initialisations: uniform, small uniform, Xavier, He.
- Gradient descent by full batch, mini-batch or stochastic updates.
- Train / validation / test split (60 / 20 / 20), standardised inputs, fixed seeds for reproducibility.
- Metrics: RMSE; classification rate, recall, precision, F-measure, confusion matrix, ROC curve.

## Experiments

Each experiment is averaged over **10 random seeds** (different splits and initialisations).

| Study | Regression | Classification |
|---|---|---|
| Learning rate, number of epochs | yes | yes |
| Number of hidden layers / neurons | yes | yes |
| Activation function, weight initialisation | yes | yes |
| Gradient-descent strategy (batch / mini-batch / stochastic) | yes | – |
| Decision boundary, ROC curve | – | yes (2-variable data) |

Datasets (`data/`): `food_truck.txt` and `houses.txt` (regression);
`scores.txt` and `iris.txt` (classification, Fisher's Iris data [UCI]).

## Selected results

On `scores.txt` (binary classification, 20 test samples per seed, mean over 10 seeds):

| Model | Test classification rate |
|---|---|
| Logistic regression (no hidden layer) | 90.5 % ± 5.7 |
| Network with hidden layers 5-10 (ReLU, sigmoid, softmax output), α = 0.005 | **97.5 % ± 4.0** |

<p>
<img src="docs/figures/cls_sc_frontiere_reference.png" width="48%" alt="Decision boundary, logistic regression">
<img src="docs/figures/cls_sc_frontiere_reseau.png" width="48%" alt="Decision boundary, 5-10 network">
</p>

The learning rate matters: with the same 5-10 network, the test rate goes from 91.5 %
(α = 0.0005) to 97.5 % (α = 0.005) and back to 91.5 % (α = 0.1).

On `food_truck.txt` (1 input variable), the network (RMSE 2.77 ± 0.37) does **not**
beat plain linear regression (RMSE 2.70 ± 0.35): with a single
predictor, extra capacity brings nothing here. Further curves and bar charts are in
[`docs/figures`](docs/figures); the discussion is in the report.

## Run it

```bash
pip install -r requirements.txt

# Experiments (run from the repository root; several minutes each)
python -m experiments.classification            # scores.txt by default
python -m experiments.classification iris.txt
python -m experiments.regression                # food_truck.txt by default
python -m experiments.regression houses.txt

# Gradient check
pytest
```

## Repository layout

```
nn_scratch/core.py        forward pass, backpropagation, activations, costs
experiments/              training loops and experiments (classification, regression)
tests/test_gradients.py   numerical gradient checking
data/                     datasets
docs/figures/             figures produced by the experiments
report/                   written report (French)
```

## Limitations

- Small datasets; no deep architectures, no regularisation, no optimiser other than gradient descent.
- The gradient is a sum over the examples (the 1/N factor is absorbed by the learning rate),
  so the effective step depends on the batch size.
- Results are reported for 10 seeds on small test sets (9 to 30 samples): standard deviations are large.

## Credits

Course module and code skeleton: Centrale Lyon. Datasets: Fisher's Iris (UCI) and
classic teaching datasets supplied with the course. Implementation, experiments and
report: Ethan Bocquet.

## License

[MIT](LICENSE)
