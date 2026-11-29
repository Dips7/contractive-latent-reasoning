# Gate 4: Revised Operator-Grounded Theory & Proofs

**Governing Implementation:** `stability_investigation/src/models_extended.py` (`MultiscaleContractiveODE`), `stability_investigation/scripts/run_gate3_bottleneck_study.py` (`FixedAlphaMultiscaleODE`)  
**Status:** Reconciled with `NEUCOM-D-26-26910` AE critique and Gate 3 frozen-checkpoint audits.

---

## 1. Exact Implemented Vector Field & Global Contraction Certificate

For $N$ nodes and $d$-dimensional node states $Z \in \mathbb{R}^{N \times d}$, we use column-major vectorization $z = \operatorname{vec}_{\text{col}}(Z) \in \mathbb{R}^{dN}$ (stacking the $d$ columns of $Z$), under which the Kronecker identity $\operatorname{vec}_{\text{col}}(A Z B) = (B^\top \otimes A)\operatorname{vec}_{\text{col}}(Z)$ holds. In `MultiscaleContractiveODE` (`models_extended.py` L76–92) and `FixedAlphaMultiscaleODE` (`run_gate3_bottleneck_study.py`), the implemented vector field is:
$$\dot{Z}(t) = \sum_{m=1}^{M} \gamma_m \tanh\!\big(P_m Z B_{m,1}\big) B_{m,2} - Z \operatorname{diag}(d) + X$$
where ($M = 2$):
- $P_1 = P = N^\top$ (bipartite-normalized directed operator, $\|P_1\|_2 \le 1$), and $P_2 = P^2$ ($\|P_2\|_2 \le \|P_1\|_2^2 \le 1$).
- `F.linear(U, W)` computes $U W^\top$, so $B_{m,1} = W_{m,1}^\top$ and $B_{m,2} = W_{m,2}^\top$, each clamped via `bounded_weight()` so $\|B_{m,1}\|_2 \le 1, \|B_{m,2}\|_2 \le 1$.
- $\gamma_m \ge 0$ with $\sum_{m=1}^M \gamma_m = 1$ (fixed $\gamma_1 = 0.6, \gamma_2 = 0.4$).
- $d \in \mathbb{R}^d_{>0}$ is fixed ($d_j = d_{\text{eff}} = 1.50$ in `FixedAlphaMultiscaleODE`) or bounded below by $d_{\text{eff},\min} = \min_j (\operatorname{softplus}(\log d_j) + d_{\text{offset}})$.

### Proposition 1 (Symmetric-Jacobian Contraction Certificate)
Under $z = \operatorname{vec}_{\text{col}}(Z)$, the Jacobian $J(z) = \frac{\partial \dot{z}}{\partial z}(z)$ of the implemented field is:
$$J(z) = \sum_{m=1}^{M} \gamma_m \big(B_{m,2}^\top \otimes I_N\big) \mathcal{D}_m(z) \big(B_{m,1}^\top \otimes P_m\big) - (\operatorname{diag}(d) \otimes I_N)$$
where $\mathcal{D}_m(z) = \operatorname{diag}\!\big(\operatorname{vec}_{\text{col}}(1 - \tanh^2(P_m Z B_{m,1}))\big)$ satisfies $\|\mathcal{D}_m(z)\|_2 \le 1$. Taking the logarithmic norm $\mu_2(J(z)) = \lambda_{\max}\!\left(\frac{J(z) + J(z)^\top}{2}\right)$:
$$\mu_2(J(z)) \le \sum_{m=1}^{M} \gamma_m \|P_m\|_2 \|B_{m,1}\|_2 \|B_{m,2}\|_2 - d_{\text{eff},\min} \triangleq \hat{\mu}_2$$
Whenever $\hat{\mu}_2 \le -\alpha < 0$ for a frozen checkpoint's operator and weight norms, the continuous-time flow is globally Demidovich contractive on $\mathbb{R}^{dN}$ with rate $\alpha$, unique equilibrium $Z^*(X)$, and Lipschitz input-to-equilibrium sensitivity $\|Z^*(X_1) - Z^*(X_2)\|_F \le \frac{1}{\alpha}\|X_1 - X_2\|_F$. $\blacksquare$

---

## 2. Linearized Equilibrium Resolvent & Mixed-Product Hop Support

Let $J_g(z^*) = \sum_{m=1}^M \gamma_m \mathcal{K}_m(z^*)$ denote the nonlinear graph-propagation Jacobian, where $\mathcal{K}_m(z^*) = (B_{m,2}^\top \otimes I_N)\mathcal{D}_m(z^*)(B_{m,1}^\top \otimes P_m)$, and let $D_{\text{diag}} = \operatorname{diag}(d) \otimes I_N$. Linearizing $0 = f(Z^*, X)$ around $Z^*$ gives $(D_{\text{diag}} - J_g(z^*))\,\delta z^* = \delta x$. Factoring $D_{\text{diag}}$ on the left yields $D_{\text{diag}}(I_{dN} - D_{\text{diag}}^{-1} J_g(z^*))\,\delta z^* = \delta x$, so:
$$\delta z^* = (I_{dN} - \mathcal{T})^{-1} D_{\text{diag}}^{-1} \delta x, \qquad \mathcal{T} \triangleq D_{\text{diag}}^{-1} J_g(z^*) = \sum_{m=1}^{M} \gamma_m D_{\text{diag}}^{-1} \mathcal{K}_m(z^*)$$

### Lemma 1 (Neumann Convergence Condition)
For fixed frozen-checkpoint weight norms, operator norms, and damping values, assume $\sum_{m=1}^M \gamma_m \|P_m\|_2 \|B_{m,1}\|_2 \|B_{m,2}\|_2 < d_{\text{eff},\min}$ (with $d_{\text{eff},\min} > 0$ and all norms and $\gamma_m \ge 0$ non-negative, which is algebraically equivalent to $\hat{\mu}_2 < 0$ for the stated bound in Proposition 1). Dividing directly by $d_{\text{eff},\min}$ and using $\|D_{\text{diag}}^{-1}\|_2 = 1/d_{\text{eff},\min}$, $\|\mathcal{D}_m(z^*)\|_2 \le 1$ (since $|\tanh'(u)| \le 1$ for all $u \in \mathbb{R}$), and submultiplicativity $\|\mathcal{K}_m(z^*)\|_2 \le \|P_m\|_2 \|B_{m,1}\|_2 \|B_{m,2}\|_2$ bounds the Euclidean operator norm of $\mathcal{T} = D_{\text{diag}}^{-1} J_g(z^*)$ uniformly over all states $z^* \in \mathbb{R}^{dN}$:
$$\|\mathcal{T}\|_2 \le \|D_{\text{diag}}^{-1}\|_2 \sum_{m=1}^{M} \gamma_m \|\mathcal{K}_m(z^*)\|_2 \le \frac{\sum_{m=1}^M \gamma_m \|P_m\|_2 \|B_{m,1}\|_2 \|B_{m,2}\|_2}{d_{\text{eff},\min}} \triangleq \rho_{\text{eff}} < 1$$
Hence the Neumann series $(I_{dN} - \mathcal{T})^{-1} = \sum_{p=0}^{\infty} \mathcal{T}^p$ converges in operator norm. $\blacksquare$

### Proposition 2 (Minimum Possible Support Order & Full Block-Resolvent Bound)
Assume each $P_m$ ($m \in \{1,\dots,M\}$) has no entries beyond $m$ directed hops, i.e., $(P_m)_{v,u} = 0$ whenever the directed shortest-path distance $d(u, v) > m$ (verified across all used graph families). Because $\mathcal{D}_m(z^*)$ is diagonal and $D_{\text{diag}}^{-1} = \operatorname{diag}(d)^{-1} \otimes I_N$ acts purely on feature channels without mixing distinct nodes, any $p$-fold term in $\mathcal{T}^p$ is a linear combination of operators whose node-to-node support is contained in the support of products $P_{m_1} P_{m_2} \cdots P_{m_p}$ ($m_r \in \{1,\dots,M\}$). By the triangle inequality on directed shortest paths, $(P_{m_1} \cdots P_{m_p})_{v,s} = 0$ whenever $\sum_{r=1}^p m_r < k \triangleq d(s, v)$. Since $\sum_{r=1}^p m_r \le Mp$, **every** term with $p < p_{\min} \triangleq \lceil k/M \rceil$ has identically zero $(v, s)$ block:
$$\big(\mathcal{T}^p\big)_{v,s} = 0 \quad \forall p < \lceil k/M \rceil$$
Under column-major vectorization $z = \operatorname{vec}_{\text{col}}(Z)$, the isometric coordinate-block injection for node $u$ is $E_u = I_d \otimes e_u \in \mathbb{R}^{dN \times d}$ ($\|E_u\|_2 = 1$, where $e_u \in \mathbb{R}^N$ is the $u$-th standard basis vector), so that $A_{v,s} = E_v^\top A E_s \in \mathbb{R}^{d \times d}$ extracts the exact $(v, s)$ block and satisfies $\|A_{v,s}\|_2 \le \|E_v\|_2 \|A\|_2 \|E_s\|_2 = \|A\|_2$. Applying the triangle inequality to the convergent Neumann series, dropping the zero terms $p < \lceil k/M \rceil$, and using submultiplicativity $\|\mathcal{T}^p\|_2 \le \|\mathcal{T}\|_2^p \le \rho_{\text{eff}}^p$:
$$\left\|\frac{\partial z^*_v}{\partial x_s}\right\|_2 \le \|D_{\text{diag}}^{-1}\|_2 \left\|\sum_{p=\lceil k/M \rceil}^{\infty} \big(\mathcal{T}^p\big)_{v,s}\right\|_2 \le \frac{1}{d_{\text{eff},\min}} \sum_{p=\lceil k/M \rceil}^{\infty} \big\|\big(\mathcal{T}^p\big)_{v,s}\big\|_2 \le \frac{1}{d_{\text{eff},\min}} \sum_{p=\lceil k/M \rceil}^{\infty} \|\mathcal{T}^p\|_2 \le \frac{\rho_{\text{eff}}^{\lceil k/M \rceil}}{d_{\text{eff},\min}(1 - \rho_{\text{eff}})}$$
**Scope Qualification:** This establishes a **support-level upper bound** on linearized equilibrium sensitivity scoped to the implemented operator and contraction condition $\hat{\mu}_2 < 0$. It does **not** guarantee that the $(v, s)$ block is non-zero, nor does it establish an empirical improvement on its own. $\blacksquare$

### Proposition 3 (Conditional Attainability of Non-Zero Support at $p_{\min}$)
Write $k = qM + r$ with $0 \le r < M$. A $(v, s)$ block at order $p_{\min} = \lceil k/M \rceil$ can be structurally supported **only if**:
1. $\gamma_M > 0$ (and $\gamma_r > 0$ when $r > 0$), so mixed products of $q$ factors of $P_M$ and (when $r > 0$) one factor of $P_r$ appear in $\mathcal{T}^{p_{\min}}$;
2. There exists a directed $k$-hop path from $s$ to $v$ realizable by that hop-factor sequence in $G$; and
3. Feature-space weights $B_{m,1}, B_{m,2}$ and non-saturating derivatives $\mathcal{D}_m(z^*)$ do not annihilate or cancel the resulting block.

*(Empirical verification of non-degeneracy is therefore reported via checkpoint branch norms $\|B_{2,1}\|_2, \|B_{2,2}\|_2$ and relative branch output contribution rather than assumed from $\gamma_2 > 0$ alone.)*

---

## 3. Calibrated $\alpha$-Comparison Framing
Holding the effective contraction margin $\alpha = d_{\text{eff}} - 1.0 = 0.50$ fixed ($d_{\text{eff}} = 1.50$, fixed relaxation time $\tau = 1/\alpha = 2.0$, and fixed Lipschitz disturbance bound $1/\alpha = 2.0$) while varying only the operator set from $\{P\}$ (`FixedAlphaBaselineODE`) to $\{P, P^2\}$ (`FixedAlphaMultiscaleODE`) isolates the effect of multiscale spatial support on bounded-horizon propagation ($T = 2.0$) without relaxing stability.
