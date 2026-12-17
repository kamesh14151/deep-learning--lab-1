## 5. Why a Single Perceptron Cannot Solve XOR & Two-Layer Solution

### Proof of Linear Inseparability

A single perceptron computes $y = \mathbb{I}(w_1 x_1 + w_2 x_2 + b > 0)$. For the four XOR points:

1. $(0,0) \to 0 \implies b \le 0$
2. $(1,0) \to 1 \implies w_1 + b > 0$
3. $(0,1) \to 1 \implies w_2 + b > 0$
4. $(1,1) \to 0 \implies w_1 + w_2 + b \le 0$

Adding inequalities (2) and (3) gives:

$$w_1 + w_2 + 2b > 0$$

Since $b \le 0$ from (1), it follows that:

$$w_1 + w_2 + b > -b \ge 0$$

This directly contradicts inequality (4) ($w_1 + w_2 + b \le 0$). Thus, no single hyperplane can separate the XOR dataset.

---

### Two-Layer Perceptron Network with Exact Weights

Using the Heaviside step activation function $H(z) = 1$ if $z > 0$, else $0$:

* **Hidden Neuron 1 (OR gate):** $w_{11}=1, w_{12}=1, b_1 = -0.5 \implies h_1 = H(x_1 + x_2 - 0.5)$
* **Hidden Neuron 2 (AND gate):** $w_{21}=1, w_{22}=1, b_2 = -1.5 \implies h_2 = H(x_1 + x_2 - 1.5)$
* **Output Neuron ($h_1 \text{ AND NOT } h_2$):** $v_1 = 1, v_2 = -2, b_{out} = -0.5 \implies y = H(h_1 - 2h_2 - 0.5)$

#### Truth Table Verification

| $x_{1}$ | $x_{2}$ | $h_{1}$ (OR) | $h_{2}$ (AND) | $h_1 - 2h_2 - 0.5$ | Output $y$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 0 | 0 | 0 | -0.5 | 0 |
| 0 | 1 | 1 | 0 | +0.5 | 1 |
| 1 | 0 | 1 | 0 | +0.5 | 1 |
| 1 | 1 | 1 | 1 | -1.5 | 0 |
