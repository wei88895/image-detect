# Position-Angle Coupling Theory, Refined Version

## Status

This note is a refinement of the earlier position-angle coupling draft. The goal
is to make the idea look less like a loose intuition and more like a concrete,
trainable module with a mathematically defensible objective.

This refined version fixes four weaknesses of the first draft:

1. it removes the circular feel of ``estimate position from angle / angle from
   position'' by using a **coarse head plus two detached residual refiners**;
2. it replaces raw angle regression with a **periodic orientation
   representation**, which is better aligned with rotated-box angle symmetry;
3. it replaces the unbounded \(1+r^2\) practical weighting with a **bounded,
   monotone aspect-ratio proxy**, which is safer for optimization;
4. it adds a **lower-bounded reliability gate**, so the auxiliary loss can be
   adaptively attenuated without mathematically collapsing to zero.

This is still a **new method proposal**, not a description of the current
implemented HRSC2016 paper baseline.

---

## 1. Core Intuition

For elongated oriented objects, angle and localization are not equally
important:

- a small center error may be tolerable,
- a small angle error may be catastrophic,
- and this asymmetry becomes stronger as aspect ratio increases.

So instead of treating orientation and localization as two unrelated scalar
targets, we refine them in two coupled directions:

1. use coarse localization to help refine angle;
2. use coarse angle to help refine localization;
3. weight this interaction more strongly for elongated objects.

The coupling should be:

- geometry-aware,
- bounded,
- differentiable,
- and compatible with the current decoupled-teacher framework.

---

## 2. Refined Module: Coarse Head + Two Residual Refiners

Let the main detector head produce a coarse oriented prediction

\[
\hat b^{(0)} = (\hat \xi^{(0)}, \hat \theta^{(0)}),
\qquad
\hat \xi^{(0)} = (\hat p^{(0)}, \hat u^{(0)}),
\qquad
\hat u^{(0)} = (\log \hat w^{(0)}, \log \hat h^{(0)}).
\]

We do **not** directly define two full competing predictors. Instead, we define
two residual refinement branches:

### 2.1 Position-conditioned angle refiner

\[
\Delta \theta_{pa} = A\big(x, \operatorname{sg}(\hat \xi^{(0)})\big),
\qquad
\tilde \theta = \hat \theta^{(0)} \oplus \Delta \theta_{pa}.
\]

Here:

- \(A\) is the position-conditioned angle refiner,
- \(\operatorname{sg}(\cdot)\) denotes stop-gradient / detach,
- \(\oplus\) is angle composition modulo the detector's periodic convention.

The detach is important. It prevents the angle branch from creating a harmful
feedback loop through the coarse localization prediction during the same update.

### 2.2 Angle-conditioned localization refiner

\[
\Delta \xi_{ap} = P\big(x, \operatorname{sg}(\hat \theta^{(0)})\big),
\qquad
\tilde \xi = \hat \xi^{(0)} + \Delta \xi_{ap}.
\]

Here:

- \(P\) is the angle-conditioned localization refiner,
- the coarse angle is also detached before being fed into the refinement path.

This turns the idea into a practical residual module rather than a circular
definition.

---

## 3. Better Angle Representation

Using raw scalar angle regression is fragile because oriented boxes are periodic.
For many rotated-box conventions, \(\theta\) and \(\theta+\pi\) can describe the
same major axis. A more stable representation is the doubled-angle embedding

\[
e(\theta) := (\cos 2\theta, \sin 2\theta) \in \mathbb{R}^2.
\]

The angular discrepancy is then measured by

\[
d_E(\theta_1,\theta_2)^2
:=
\|e(\theta_1)-e(\theta_2)\|_2^2.
\]

For local errors, this is equivalent to squared wrapped angular distance up to a
constant factor:

\[
d_E(\theta_1,\theta_2)^2 \asymp d_\Theta(\theta_1,\theta_2)^2.
\]

Therefore, the angle branch should preferably predict in the periodic embedding
space rather than as an unconstrained scalar.

---

## 4. Geometry Sensitivity: Raw Theory vs. Practical Weighting

Let

\[
s = \min(w,h),
\qquad
r = \frac{\max(w,h)}{\min(w,h)} \ge 1
\]

denote short side and aspect ratio.

### Proposition 1. Raw geometry sensitivity scales with aspect ratio.

For local perturbations of an oriented box \(b=(p,u,\theta)\), the normalized
corner-displacement error satisfies

\[
\frac{1}{4s^2}\sum_{j=1}^4 \|q_j(\hat b)-q_j(b)\|_2^2
\le
C\left(
\|\hat\xi-\xi\|_s^2 + (1+r^2)d_\Theta(\hat\theta,\theta)^2
\right)
+
O(\|\Delta\|^3),
\]

where

\[
\|\hat\xi-\xi\|_s^2
:=
\frac{\|\hat p-p\|_2^2}{s^2} + \|\hat u-u\|_2^2.
\]

The key point is the factor \(1+r^2\): the geometric cost of angle error grows
with elongation.

### Why not directly use \(1+r^2\) in practice?

Because it is mathematically informative but optimization-wise too aggressive.
For extremely long objects, the raw factor may dominate the total loss.

So we separate:

- **raw theory**: angle sensitivity scales like \(1+r^2\),
- **practical weighting**: use a bounded monotone proxy \(\omega(r)\).

---

## 5. Bounded Aspect-Ratio Proxy

We define a bounded monotone function

\[
\omega(r)
:=
1 + \kappa \,\sigma\!\big(a(\log r - \log r_0)\big),
\]

where:

- \(\sigma(\cdot)\) is the logistic sigmoid,
- \(r_0\) is the turning-point aspect ratio,
- \(\kappa > 0\) controls the maximum extra angular emphasis,
- \(a > 0\) controls sharpness.

Then

\[
1 \le \omega(r) \le 1+\kappa,
\qquad
\omega'(r)\ge 0.
\]

This is important because it gives us:

- aspect-ratio awareness,
- bounded gradients,
- easy optimization control.

In training, the cleanest choice is to compute \(r\) from the **matched
ground-truth box**, not from a noisy predicted box. This avoids turning the
weight itself into a moving target.

---

## 6. Reliability Gate Without Collapse

The auxiliary coupling should be weaker when the two refinement routes disagree
severely. But if the gate can shrink all the way to zero, the mathematics
becomes weak and the auxiliary mechanism may collapse.

We therefore define a detached agreement score

\[
c
:=
\exp\!\big(-\tau\,\operatorname{sg}(L_{\mathrm{cons}})\big)\in (0,1],
\]

and then a **lower-bounded** gate

\[
g(c) := \rho + (1-\rho)c,
\qquad
0 < \rho \le 1.
\]

Hence

\[
\rho \le g(c) \le 1.
\]

This achieves two goals:

- if disagreement is high, the coupling is attenuated;
- but it never vanishes completely.

That lower bound is what makes a clean upper-bound theorem possible.

---

## 7. Loss Definition

We now define the refined auxiliary losses.

### 7.1 Position-conditioned angle loss

\[
L_{p\rightarrow a}
:=
\|e(\tilde\theta)-e(\theta)\|_2^2.
\]

### 7.2 Angle-conditioned localization loss

\[
L_{a\rightarrow p}
:=
\|\tilde\xi-\xi\|_s^2.
\]

### 7.3 Consistency loss

\[
L_{\mathrm{cons}}
:=
\|\tilde\xi-\hat\xi^{(0)}\|_s^2
+
\|e(\tilde\theta)-e(\hat\theta^{(0)})\|_2^2.
\]

### 7.4 Dynamic coupled loss

\[
L_{\mathrm{couple}}
:=
\lambda_{pa}(r,c)L_{p\rightarrow a}
+
\lambda_{ap}(r,c)L_{a\rightarrow p}
+
\lambda_{\mathrm{cons}}(r,c)L_{\mathrm{cons}}.
\]

We choose

\[
\lambda_{pa}(r,c)
=
\alpha_{pa}\,\omega(r)\,g(c),
\]

\[
\lambda_{ap}(r,c)
=
\alpha_{ap}\,g(c),
\]

\[
\lambda_{\mathrm{cons}}(r,c)
=
\alpha_{\mathrm{cons}}\,\omega(r)\,g(c),
\]

with positive constants
\(\alpha_{pa},\alpha_{ap},\alpha_{\mathrm{cons}}>0\).

This is more refined than the first draft because:

- angle-sensitive paths scale with \(\omega(r)\),
- all paths are modulated by a reliability gate,
- but the lower bound \(\rho\) keeps the loss mathematically nondegenerate.

---

## 8. Main Practical Surrogate

We define the bounded geometry surrogate

\[
G_\omega(b,\hat b^{(0)})
:=
\|\hat\xi^{(0)}-\xi\|_s^2
+
\omega(r)\,\|e(\hat\theta^{(0)})-e(\theta)\|_2^2.
\]

This is the refined practical surrogate. It replaces the earlier raw
\((1+r^2)\)-weighted surrogate in the theorem, while remaining motivated by the
same geometry.

---

## 9. Main Theorem

### Theorem 1. The refined bidirectional coupling upper-bounds a bounded geometry surrogate.

Assume \(\omega(r)\ge 1\) and \(g(c)\in[\rho,1]\) with \(0<\rho\le 1\). Then

\[
G_\omega(b,\hat b^{(0)})
\le
2L_{a\rightarrow p}
+
2\omega(r)L_{p\rightarrow a}
+
2\omega(r)L_{\mathrm{cons}}.
\]

Consequently, if the coefficients satisfy

\[
\alpha_{ap}\rho \ge 2,
\qquad
\alpha_{pa}\rho \ge 2,
\qquad
\alpha_{\mathrm{cons}}\rho \ge 2,
\]

then

\[
G_\omega(b,\hat b^{(0)}) \le L_{\mathrm{couple}}.
\]

### Proof

For the localization part, by the Euclidean triangle inequality,

\[
\|\hat\xi^{(0)}-\xi\|_s^2
\le
2\|\hat\xi^{(0)}-\tilde\xi\|_s^2
+
2\|\tilde\xi-\xi\|_s^2.
\]

For the orientation embedding,

\[
\|e(\hat\theta^{(0)})-e(\theta)\|_2^2
\le
2\|e(\hat\theta^{(0)})-e(\tilde\theta)\|_2^2
+
2\|e(\tilde\theta)-e(\theta)\|_2^2.
\]

Multiply the second inequality by \(\omega(r)\) and add the first:

\[
\begin{aligned}
G_\omega(b,\hat b^{(0)})
&\le
2\|\hat\xi^{(0)}-\tilde\xi\|_s^2
+
2\|\tilde\xi-\xi\|_s^2 \\
&\quad
+
2\omega(r)\|e(\hat\theta^{(0)})-e(\tilde\theta)\|_2^2
+
2\omega(r)\|e(\tilde\theta)-e(\theta)\|_2^2.
\end{aligned}
\]

Now substitute the definitions of \(L_{a\rightarrow p}\),
\(L_{p\rightarrow a}\), and \(L_{\mathrm{cons}}\). Since \(\omega(r)\ge 1\),

\[
2\|\hat\xi^{(0)}-\tilde\xi\|_s^2
\le
2\omega(r)\|\hat\xi^{(0)}-\tilde\xi\|_s^2.
\]

Therefore,

\[
G_\omega(b,\hat b^{(0)})
\le
2L_{a\rightarrow p}
+
2\omega(r)L_{p\rightarrow a}
+
2\omega(r)L_{\mathrm{cons}}.
\]

Next, because \(g(c)\ge \rho\),

\[
\lambda_{ap}(r,c)\ge \alpha_{ap}\rho,
\qquad
\lambda_{pa}(r,c)\ge \alpha_{pa}\rho\,\omega(r),
\qquad
\lambda_{\mathrm{cons}}(r,c)\ge \alpha_{\mathrm{cons}}\rho\,\omega(r).
\]

If \(\alpha_{ap}\rho \ge 2\), \(\alpha_{pa}\rho \ge 2\),
and \(\alpha_{\mathrm{cons}}\rho \ge 2\), then
\(L_{\mathrm{couple}}\) dominates the right-hand side termwise, hence

\[
G_\omega(b,\hat b^{(0)}) \le L_{\mathrm{couple}}.
\]

This proves the theorem.

### Interpretation

This theorem is stronger than the first draft in practice:

- it uses a bounded practical weight \(\omega(r)\),
- it includes a reliability gate \(g(c)\),
- it still produces a clean upper bound.

But it is still conservative:

- it does not prove AP or mAP improvement,
- it only proves better alignment with an elongated-object geometry surrogate.

---

## 10. Optimization-Stability Proposition

### Proposition 2. The refined coupling cannot grow unboundedly if the branch losses are bounded.

Assume there exist finite constants \(M_{pa}, M_{ap}, M_{cons}\) such that

\[
L_{p\rightarrow a}\le M_{pa},
\qquad
L_{a\rightarrow p}\le M_{ap},
\qquad
L_{\mathrm{cons}}\le M_{cons},
\]

and \(\omega(r)\le \omega_{\max}\), \(g(c)\le 1\). Then

\[
L_{\mathrm{couple}}
\le
\alpha_{pa}\omega_{\max} M_{pa}
+
\alpha_{ap}M_{ap}
+
\alpha_{\mathrm{cons}}\omega_{\max}M_{cons}.
\]

Hence the new auxiliary mechanism is uniformly bounded whenever the component
losses are bounded.

### Interpretation

This proposition is simple, but it matters. It says the refined design has a
built-in cap:

- no unbounded aspect-ratio explosion,
- no unbounded gate explosion,
- no implicit pressure to let a single auxiliary term dominate training.

That is exactly what the original first draft lacked.

---

## 11. Why This Version Is Better Than the First Draft

The first draft had three practical weaknesses:

1. **too much circularity**
   - full predictors conditioned on each other looked conceptually elegant but
     implementation-wise awkward;
2. **too much weight growth**
   - the raw \(1+r^2\) scaling is a nice theoretical signal but a bad practical
     loss coefficient;
3. **no anti-collapse gate**
   - a free-form confidence gate could have shrunk the auxiliary loss to nearly
     zero, weakening both training and analysis.

The refined version fixes all three:

- residual refiners instead of full competing heads,
- bounded monotone \(\omega(r)\) instead of raw \(1+r^2\),
- lower-bounded gate \(g(c)\) instead of unrestricted attenuation.

---

## 12. How It Fits the Current Repository

The cleanest way to integrate this into the present codebase would be:

1. keep `ReDetSelfDistillRE` and the decoupled frozen teacher unchanged;
2. keep KD and RE semantics unchanged;
3. add a new optional coupling module on the student side only;
4. compute aspect-ratio weights from matched GT boxes during training;
5. attach the coupled loss as another optional auxiliary term, just like RE.

In other words, this refined idea is compatible with the repository's current
incremental-enhancement philosophy. It does **not** require rewriting the whole
training framework.

---

## 13. Safe Paper-Level Claim

If later implemented and experimentally validated, the safest second-innovation
statement would be:

> We introduce an aspect-ratio-aware bidirectional coupling between
> position-conditioned angle refinement and angle-conditioned localization
> refinement. The resulting dynamic auxiliary loss upper-bounds a bounded
> elongated-object geometry surrogate and provides a principled way to emphasize
> orientation-sensitive supervision on long targets without destabilizing the
> overall detector.

What this sentence **does not** claim:

- no universal mAP theorem,
- no proof that it must beat RE,
- no claim that the current HRSC2016 evidence already validates it.

---

## 14. Recommendation

This refined version is now strong enough to serve as:

- a theory-backed future method,
- a new optional module design,
- or a replacement candidate for the current second innovation **only after**
  implementation and at least minimal ablation on HRSC2016.

Before that implementation step, it should be presented as:

- a mathematically motivated extension,
- not yet the paper's already-proven empirical contribution.
