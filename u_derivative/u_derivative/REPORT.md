# Hubbard U contributions to forces and virials

## Derivatives

For a geometry-dependent Hubbard parameter, let $X_i=\partial E/\partial U_i$.
The additional force on atom $a$ and the global virial correction are

$$
\Delta \mathbf F_a = -\sum_i X_i \frac{\partial U_i}{\partial \mathbf R_a},
\qquad
\Delta W_{\alpha\beta} =
-\sum_i X_i \frac{\partial U_i}{\partial \epsilon_{\alpha\beta}}.
$$

The PyTorch adapter contracts the coordinate and strain derivatives with the
energy response. It strains the cell and positions together. Passing explicit
U values selects the fixed-U path for comparison to reference forces. Supplying
both U and response labels allows training the energy response at those sites.
The existing DeePMD trainer and inference entry points remain unchanged.

For collinear Dudarev calculations with real Fe 3d occupation matrices, the site
response is half the spin sum of the trace of $n-n^2$. Matrix multiplication
retains off-diagonal terms. A total Hubbard energy alone constrains only the
weighted sum of responses. The radial reference uses a shared response within
each frame when site labels are unavailable.

## Fe reference results

The reference calculation uses 16 atoms per frame. The table reports root mean
square energy residuals for consecutive retained frames. The model column adds
the work of the radial force correction. The label column instead subtracts
the measured change in U weighted by the initial response of each pair.

| Temperature | Pairs | Fixed U (eV) | Model (eV) | Labels (eV) |
| ----------- | ----: | -----------: | ---------: | ----------: |
| 300 K       |    76 |       0.4052 |     0.4045 |      0.0173 |
| 1000 K      |    78 |       0.1653 |     0.1620 |      0.0663 |

At 300 K the mean frame RMS force correction is 0.0434 eV/Å with site responses
from the occupation matrices. The reduction to 0.0173 eV uses measured U labels.
It does not establish predictive accuracy for a trained MLU model.

## Verification

The NumPy tests use synthetic structures and QE records. The PyTorch checks
use seeded, untrained networks and cover forces, strain, ghost atoms, and
response gradients. They test differentiation independently of prediction
accuracy. The radial reference assumes orthogonal cells and smooth displacements
away from image and cutoff boundaries.
