# Modelling 3-Body Particle Decays on a Dalitz Plot

A Python simulation and amplitude-fitting study of the three-body pseudoscalar meson decay $D_s^+ \rightarrow K^+ K^- \pi^+$. Using Monte Carlo phase-space generation, relativistic Breit–Wigner resonance models, and unbinned maximum log-likelihood estimation, this project simulates quantum-mechanical interference between competing intermediate decay pathways and recovers the underlying interference parameters from data.

---

## Physics Background

### Resonant Three-Body Decays & Quantum Interference

The $D_s^+$ meson is a bound state of a charm and an anti-strange quark ($c\bar{s}$). Its decay into two kaons and a pion,

$$
D_s^+ \rightarrow K^+ K^- \pi^+
$$

can proceed via short-lived intermediate particles (**resonances**). Two competing decay pathways $A$ and $B$ lead from the same initial state to the exact same final state:

$$
D_s^+ \rightarrow A(\rightarrow K^+ K^-)\,\pi^+
$$

$$
D_s^+ \rightarrow K^+\,B(\rightarrow K^- \pi^+)
$$

Because these pathways are experimentally indistinguishable, their complex quantum-mechanical decay amplitudes add coherently before squaring, producing constructive and destructive interference patterns across the phase space—analogous to Young's double-slit experiment.

### The Dalitz Plot

Because the $D_s^+$ meson, kaons, and pions are spin-0 pseudoscalar particles, the kinematics of each three-body decay event are fully described by just two independent variables: the squared invariant masses of two pairs of final-state particles,

- $m^2_{KK} \equiv m^2(K^+ K^-)$
- $m^2_{K\pi} \equiv m^2(K^- \pi^+)$

Plotting decay events on the $(m^2_{KK}, m^2_{K\pi})$ plane produces a **Dalitz plot**:

- Conservation of four-momentum restricts events to a closed kinematically allowed region.
- Uniform phase-space decays populate this region with constant density.
- Intermediate resonances appear as dense horizontal or vertical bands around $m^2 \approx m_{\text{res}}^2$, while quantum interference modulates the event density where bands overlap.

### Model Parameters

The simulation uses natural units ($c = 1$) with toy spinless resonances:

| Quantity | Symbol | Value |
| :--- | :---: | :---: |
| $D_s^+$ meson mass | $m_{D_s}$ | $1.970\ \text{GeV}/c^2$ |
| Charged kaon mass | $m_K$ | $0.498\ \text{GeV}/c^2$ |
| Charged pion mass | $m_\pi$ | $0.135\ \text{GeV}/c^2$ |
| $K^+K^-$ resonance mass & width | $m_{R_1},\ \Gamma_1$ | $1.30\ \text{GeV}/c^2,\ 0.015\ \text{GeV}/c^2$ |
| $K^-\pi^+$ resonance mass & width | $m_{R_2},\ \Gamma_2$ | $1.05\ \text{GeV}/c^2,\ 0.015\ \text{GeV}/c^2$ |

---

## What This Project Implements

All simulation, optimisation, and plotting routines are implemented in [`Dalitz plots.py`](Dalitz%20plots.py):

### 1. Uniform Phase-Space Monte Carlo Generator
- Computes the exact kinematically allowed bounds $[m^2_{K\pi,\min}, m^2_{K\pi,\max}]$ for any $m^2_{KK} \in [(m_a + m_b)^2, (m_d - m_c)^2]$ via two-body subsystem energies, momenta, and the Källén function $\lambda(x, y, z) = x^2 + y^2 + z^2 - 2xy - 2xz - 2yz$.
- Generates uniformly distributed phase-space events using vectorised **accept–reject Monte Carlo** sampling, weighting $m^2_{KK}$ proposals by the local slice height $\Delta m^2_{K\pi}$ and dynamically adapting batch sizes from an exponential moving average of the acceptance rate to return an exact sample size $n$.
- Visualises $n = 100{,}000$ uniform events on a $300 \times 300$-bin Dalitz plot.

### 2. Single-Resonance Breit–Wigner Simulation
- Models an isolated resonance in the $K^+K^-$ channel with a complex relativistic Breit–Wigner propagator (neglecting spin and form factors):

$$
A(m^2_{KK}) = \frac{1}{(m_{\text{res}}^2 - m^2_{KK}) - i(m_{\text{res}}\Gamma_{\text{res}})}
$$

- Samples $n = 5{,}000$ signal events distributed according to $|A(m^2_{KK})|^2$ via von Neumann rejection sampling over phase-space proposals, producing a vertical resonance band at $m^2_{KK} \approx 1.69\ \text{GeV}^2/c^4$ alongside $10{,}000$ uniform background events.

### 3. Coherent Two-Resonance Interference
- Introduces a second interfering Breit–Wigner resonance in the $K^-\pi^+$ subsystem and combines both channels coherently:

$$
A_{\text{tot}}(m^2_{KK}, m^2_{K\pi}) = a_1 A_1(m^2_{KK}) + a_2 A_2(m^2_{K\pi}), \qquad a_i = r_i e^{i\theta_i}
$$

- Fixing $a_1 = 1$ ($r_1 = 1, \theta_1 = 0$) as the reference channel and setting $r_2 = 1.0$, 2D rejection sampling generates $n = 5{,}000$ signal events for relative phases $\theta_2 = 0$, $\theta_2 = \pi$, and $\theta_2 = \pi/2$, illustrating the shift between constructive and destructive interference in the band-crossing region.

### 4. Unbinned Maximum Log-Likelihood Fit & 1D Projections
- Fits the simulated $(r_2 = 1.0, \theta_2 = \pi)$ signal sample ($n = 5{,}000$ events, background-free) to recover both $r_2$ and $\theta_2$ by minimising the unbinned Negative Log-Likelihood (NLL):

$$
-\ln \mathcal{L}(r_2, \theta_2) = -\sum_{i=1}^{n} \ln f(x_i; r_2, \theta_2), \qquad f(x_i; r_2, \theta_2) = \frac{|A_{\text{tot}}(x_i; r_2, \theta_2)|^2}{\mathcal{N}(r_2, \theta_2)}
$$

- **Monte Carlo Normalisation & Precomputation**: Evaluates the phase-space normalisation integral $\mathcal{N}(r_2, \theta_2)$ via Monte Carlo integration over $50{,}000$ uniform phase-space events. Parameter-independent amplitude bilinear terms ($|A_1|^2$, $|A_2|^2$, $\operatorname{Re}(A_2 A_1^*)$, and $\operatorname{Im}(A_2 A_1^*)$) are precomputed once before optimisation so each NLL step reduces to fast vectorised array operations.
- Minimises the NLL with SciPy's bounded `L-BFGS-B` optimiser (`scipy.optimize.minimize`), recovering:
  - $r_2 \approx 1.026$ (true value: $1.000$)
  - $\theta_2 \approx 3.074\ \text{rad}$ (true value: $\pi \approx 3.142\ \text{rad}$)
- Projects both the event data (with $\sqrt{N}$ Poisson error bars) and the normalised MC-weighted fit onto 60-bin 1D histograms of $m^2(K^+K^-)$ and $m^2(K^-\pi^+)$.

---

## Getting Started

### Prerequisites

- Python 3.9+
- `numpy`
- `scipy`
- `matplotlib`

Install the dependencies with `pip`:

```bash
pip install numpy scipy matplotlib
```

### Running the Simulation & Fit

```bash
python "Dalitz plots.py"
```

Running the script prints the fitted $(r_2, \theta_2)$ parameters to the console and displays the generated 2D Dalitz plots and 1D fit projections.
