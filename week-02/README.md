# Week 2 · Study-time Statistics

**Mathematics & Statistics for Machine Learning: Sheet 5 Mini-Lab & Weekly Deliverable**

This lab takes 8 days of study hours and works out the mean, median, variance and standard
deviation. It then pairs the hours with quiz marks to compute a dot product, covariance and
correlation. It tests what one outlier and a constant vector do to these values. Finally, it
fits a line with gradient descent at two learning rates and compares the loss curves.

## Folder structure

```
week-02/
├── walkthrough/
│   ├── walkthrough.py          # Sheet 3 walkthrough, reproduced with the supplied inputs
│   └── output.txt              # its actual output
├── independent/
│   ├── study_stats.py          # independent task (my own data)
│   └── output/
│       ├── results.txt         # full actual output, with calculation steps
│       └── loss_vs_iteration.png
├── requirements.txt
└── README.md
```

## How to run

You need Python 3.9 or later.

```bash
cd week-02
pip install -r requirements.txt

# walkthrough (supplied inputs)
cd walkthrough
python walkthrough.py

# independent task (writes output/results.txt and output/loss_vs_iteration.png)
cd ../independent
python study_stats.py
```

**Dependencies:** `numpy` (cross-checks and gradient descent) and `matplotlib` (the loss plot).
The statistics in `study_stats.py` are written by hand in plain Python from the formulas.
NumPy is used only to check that they are correct.

## Data provenance

- **Walkthrough:** the sample paired data given in the task brief,
  `study_hours = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]` and
  `quiz_marks = [42, 48, 55, 62, 68, 74, 81, 88]`.
- **Independent task:** a self-created synthetic sample of 8 days of study hours and quiz marks,
  typed directly into `study_stats.py`. It does not come from any external file or real person.

| Day | Mon | Tue | Wed | Thu | Fri | Sat | Sun | Mon2 |
|---|---|---|---|---|---|---|---|---|
| Study hours | 2.0 | 3.5 | 0.5 | 4.5 | 2.0 | 3.0 | 5.0 | 1.5 |
| Quiz marks | 58 | 72 | 40 | 84 | 60 | 66 | 90 | 50 |

## Variance convention

Both conventions are reported, and each output line says which one it is:

- **Population variance** = Σ(x − x̄)² / **n**. Use it when the 8 days *are* the whole group of interest.
- **Sample variance** = Σ(x − x̄)² / **(n − 1)** (Bessel's correction). Use it when the 8 days are a
  sample used to estimate a longer-run study habit.

**Covariance, correlation and the main "std" value use the sample (n − 1) convention**,
which matches `np.cov` and `np.std(ddof=1)`. Pearson r comes out the same under either
convention, because the n − 1 cancels out.

## Calculation steps (independent data)

**Mean:** (2.0 + 3.5 + 0.5 + 4.5 + 2.0 + 3.0 + 5.0 + 1.5) / 8 = 22.0 / 8 = **2.75 h**

**Median:** sorted = [0.5, 1.5, 2.0, 2.0, 3.0, 3.5, 4.5, 5.0]. With n = 8 (even), the median is
the average of the 4th and 5th values: (2.0 + 3.0) / 2 = **2.50 h**

**Variance:**

| x | x − x̄ | (x − x̄)² |
|---:|---:|---:|
| 2.0 | −0.75 | 0.5625 |
| 3.5 | +0.75 | 0.5625 |
| 0.5 | −2.25 | 5.0625 |
| 4.5 | +1.75 | 3.0625 |
| 2.0 | −0.75 | 0.5625 |
| 3.0 | +0.25 | 0.0625 |
| 5.0 | +2.25 | 5.0625 |
| 1.5 | −1.25 | 1.5625 |
| | **SS =** | **16.5000** |

- Population variance = 16.5 / 8 = **2.0625**, population std = √2.0625 = **1.4361**
- Sample variance = 16.5 / 7 = **2.3571**, sample std = √2.3571 = **1.5353**

**Dot product** (hours · marks) = 2.0·58 + 3.5·72 + 0.5·40 + 4.5·84 + 2.0·60 + 3.0·66 + 5.0·90 + 1.5·50 = **1609.0**

**Covariance:** mean marks = 65.0. Σ(x − x̄)(y − ȳ) = 179.0, so the sample covariance = 179.0 / 7 = **25.5714**

**Correlation:** r = 25.5714 / (1.5353 × 16.7332) = **0.9954**

`study_stats.py` prints all of these steps and checks every value against NumPy.
All 8 values match.

## Actual output

| Statistic | Walkthrough (supplied) | Independent (my data) |
|---|---:|---:|
| Mean | 2.8125 | 2.7500 |
| Median | 2.7500 | 2.5000 |
| Population variance | 1.5586 | 2.0625 |
| Sample variance | 1.7812 | 2.3571 |
| Sample std | 1.3346 | 1.5353 |
| Dot product | 1606.0 | 1609.0 |
| Sample covariance | 21.3036 | 25.5714 |
| Pearson r | 0.9950 | 0.9954 |

The full output is in [`walkthrough/output.txt`](walkthrough/output.txt) and
[`independent/output/results.txt`](independent/output/results.txt).

### Outlier test: Sunday 5.0 → 25.0 hours

| Statistic | Original | With outlier | Change |
|---|---:|---:|---:|
| Mean | 2.7500 | 5.2500 | +2.50 (almost ×2) |
| **Median** | **2.5000** | **2.5000** | **0.00** |
| Population variance | 2.0625 | 57.0625 | ×27.7 |
| Sample variance | 2.3571 | 65.2143 | ×27.7 |
| Sample std | 1.5353 | 8.0755 | ×5.3 |
| Pearson r | 0.9954 | 0.7178 | −0.28 |

### Constant vector test: [5, 5, 5, 5, 5, 5, 5, 5]

The mean and median are 5, and the variance and std are 0. Correlation is r = cov / (sd_x · sd_y),
so here it would divide by zero. `correlation()` checks for a zero std first and returns
`None`, reported as "undefined", so the script doesn't crash. For comparison, NumPy's `np.corrcoef`
quietly returns `nan` on the same input, with a `RuntimeWarning`.

### Gradient descent: lr = 0.01 vs lr = 0.1

The model is marks = w · hours + b, with MSE loss. It starts at w = b = 0 and runs 200 iterations.

| Iteration | lr = 0.01 | lr = 0.1 |
|---:|---:|---:|
| 1 | 4470.0 | 4470.0 |
| 2 | 2869.1 | 5218.3 |
| 10 | 239.7 | 18,819 |
| 50 | 128.9 | 1.32 × 10⁷ |
| 200 | **40.8** | **6.35 × 10¹⁷** |

The closed-form least-squares answer is w = 10.85, b = 35.17, with a minimum loss of 2.27.

![Loss vs iteration](independent/output/loss_vs_iteration.png)

## Observations

1. **Learning rate 0.1 makes gradient descent diverge. This is the main "error" I hit.**
   At lr = 0.1 the loss goes *up* on every step and reaches 6 × 10¹⁷ after 200 iterations.
   The reason is that the loss surface has a largest curvature (Hessian eigenvalue) of 20.85.
   Gradient descent is only stable when lr < 2 / 20.85 ≈ **0.096**, so 0.1 is just over the limit.
   Each step overshoots the minimum by more than it corrects, and the error grows by the same
   factor every step. That is why the line on the log-scale plot is straight. lr = 0.01 is stable,
   but it is slow. After 200 iterations the loss is 40.8, still well above the best of 2.27,
   because the intercept `b` takes a long time to settle. More iterations, centring or scaling
   the hours, or an lr just under 0.096 would all speed it up.
2. **The outlier moves the mean and variance a lot, but not the median.**
   Changing one value out of 8 from 5 to 25 almost doubled the mean (2.75 → 5.25) and made the
   variance about 28 times larger. That is because variance squares the deviations, so the
   value 25, which is 19.75 h from the new mean, counts for (19.75)² ≈ 390. The median stayed
   at 2.5, because it depends only on the middle two sorted values. A 25-hour study day is
   also impossible, since a day has only 24 hours. In real data it would be a typing error
   (most likely 2.5), and should be checked and fixed rather than averaged in. The median
   and IQR are more robust summaries when outliers are possible.
3. **Hours and marks are strongly correlated (r ≈ 0.995), but this does not show that studying
   *causes* the higher marks.** Correlation only says the two move together in these 8 days.
   Topic difficulty, sleep, or studying more on days before an easy quiz could produce the same
   pattern. The data is also synthetic and only n = 8. The outlier test also shows how fragile
   r is: one bad value dropped it from 0.995 to 0.718.

## Limitations

- n = 8 is very small, so none of these statistics would be reliable estimates of a real habit.
- The data is synthetic and was made fairly linear on purpose, so the high r is partly by design.
- Gradient descent uses a fixed learning rate and raw (unscaled) features, which is why it is
  sensitive to the learning rate.
- The walkthrough folder reproduces the Sheet 3 steps with the sample inputs from the task brief.
