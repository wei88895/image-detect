# Position-Angle Bidirectional Coupling: Theory Draft

## Status

This note is a **candidate replacement** for the current second innovation at the
theory level. It is intentionally written as a **new method proposal** rather
than a claim about the already completed HRSC2016 evidence. The mathematics
below is designed to be:

- consistent with the current paper's conservative style,
- strong on surrogate / geometry-risk analysis,
- explicit about what it does **not** prove.

In particular, the derivations below **do not prove universal mAP gain**. They
only justify why a bidirectional position-angle coupling can be more suitable
for elongated oriented objects than a geometry-agnostic fixed auxiliary loss.

---

## 1. Motivation

For elongated oriented objects such as ships, a small angle error can produce a
large endpoint displacement and a large IoU drop. This suggests that the
geometry of oriented detection is **asymmetric**:

- localization errors affect angle estimation,
- angle errors affect localization,
- and the second effect becomes stronger as aspect ratio increases.

This motivates a bidirectional auxiliary mechanism:

1. **Position-conditioned angle estimation**
   - estimate the angle after obtaining a coarse localization cue;
2. **Angle-conditioned localization**
   - refine localization after obtaining a coarse orientation cue;
3. **Aspect-ratio-aware dynamic weighting**
   - increase the angular part of the coupling for elongated objects.

The point is not to replace the main detection loss, but to add a geometry-aware
surrogate that better matches the anisotropy of oriented boxes.

---

## 2. Notation

Let an oriented box be

\[
b = (p, u, \theta),
\qquad
p = (x_c, y_c) \in \mathbb{R}^2,
\qquad
u = (\log w, \log h) \in \mathbb{R}^2,
\qquad
\theta \in \Theta.
\]

Using log-scale parameters makes the localization term scale-stable. Let

\[
s = \min(w,h), \qquad r = \frac{\max(w,h)}{\min(w,h)} \ge 1
\]

denote the short side and aspect ratio, respectively.

Let the detector's coarse prediction be

\[
\hat b = (\hat p, \hat u, \hat \theta).
\]

We define the normalized localization error

\[
\|\hat \xi - \xi\|_s^2
:=
\frac{\|\hat p - p\|_2^2}{s^2} + \|\hat u - u\|_2^2,
\qquad
\xi := (p,u),
\qquad
\hat \xi := (\hat p,\hat u).
\]

Let \(d_\Theta(\cdot,\cdot)\) be a wrapped angular distance, for example

\[
d_\Theta(\theta_1,\theta_2)
:=
\min_{k \in \mathbb{Z}} |\theta_1 - \theta_2 + k\pi|,
\]

adapted to the angle convention actually used in the detector.

---

## 3. Geometry Risk for Elongated Oriented Boxes

We define the aspect-ratio-aware geometry surrogate

\[
G_r(b,\hat b)
:=
\|\hat \xi - \xi\|_s^2
+
(1+r^2)\, d_\Theta(\hat\theta,\theta)^2.
\]

This surrogate expresses a key asymmetry:

- localization error has a normalized isotropic term,
- angular error is weighted by \(1+r^2\),
- so the same angle error is penalized more heavily when the object is more
  elongated.

### Proposition 1. Elongated boxes are more sensitive to angle error.

Let \(q_1(b),\dots,q_4(b)\) be the four corners of the oriented box \(b\). Assume
the prediction error is local, i.e. \(\|\hat p-p\|, \|\hat u-u\|\), and
\(d_\Theta(\hat\theta,\theta)\) are sufficiently small. Then there exists a
constant \(C>0\), depending only on bounded size ranges, such that

\[
\frac{1}{4s^2}\sum_{j=1}^4 \|q_j(\hat b)-q_j(b)\|_2^2
\;\le\;
C\, G_r(b,\hat b)
+
O(\| \Delta \|^3),
\]

where \(\Delta\) collects the prediction perturbations.

#### Proof sketch

Write each corner as

\[
q_j(b) = p + R_\theta v_j(w,h),
\]

where \(R_\theta\) is the 2D rotation matrix and
\(v_j(w,h)\in\{(\pm w/2,\pm h/2)\}\).

Take a first-order Taylor expansion around \(b\):

\[
q_j(\hat b)-q_j(b)
\approx
\frac{\partial q_j}{\partial p}\Delta p

+
\frac{\partial q_j}{\partial u}\Delta u

+
\frac{\partial q_j}{\partial \theta}\Delta \theta.
\]

Now:

\[
\left\|
\frac{\partial q_j}{\partial p}
\right\| = 1,
\qquad
\left\|
\frac{\partial q_j}{\partial u}
\right\|
\le C_1 \max(w,h),
\]

and, crucially,

\[
\left\|
\frac{\partial q_j}{\partial \theta}
\right\|

=
\|R_\theta J v_j(w,h)\|

=
\|v_j(w,h)\|

\le
\frac{1}{2}\sqrt{w^2+h^2}

=
\frac{s}{2}\sqrt{1+r^2}.
\]

Therefore, after normalizing by \(s^2\), the angular contribution scales like
\(1+r^2\), which proves that angular sensitivity increases with aspect ratio.
Summing the corner errors and absorbing higher-order terms yields the claim.

#### Interpretation

This proposition does **not** say angle is always more important than location.
It says that, for elongated boxes, angle error contributes more strongly to the
box geometry. This is the mathematical reason to use an aspect-ratio-aware
coupling instead of a geometry-agnostic fixed penalty.

---

## 4. Bidirectional Coupling Branches

Let the coarse detector produce \((\hat \xi,\hat \theta)\). We introduce two
auxiliary branches:

### 4.1 Position-conditioned angle branch

\[
\tilde \theta = A(x,\hat \xi),
\]

where \(A\) estimates angle from the image and a coarse localization cue.

The auxiliary angle loss is

\[
L_{p \rightarrow a}
:=
d_\Theta(\tilde\theta,\theta)^2.
\]

### 4.2 Angle-conditioned localization branch

\[
\tilde \xi = P(x,\hat \theta),
\]

where \(P\) refines localization from the image and a coarse orientation cue.

The auxiliary localization loss is

\[
L_{a \rightarrow p}
:=
\|\tilde\xi - \xi\|_s^2.
\]

### 4.3 Cross-order consistency

The two auxiliary routes should not drift arbitrarily away from the main head.
We therefore define

\[
L_{\mathrm{cons}}
:=
\|\hat\xi-\tilde\xi\|_s^2

+
d_\Theta(\hat\theta,\tilde\theta)^2.
\]

This term does not say the auxiliary branches are always correct. It only says
that once the detector has formed a coarse geometric hypothesis, the auxiliary
routes should stay coherent with it.

---

## 5. Dynamic Coupling Loss

We define the geometry-aware auxiliary loss

\[
L_{\mathrm{couple}}
:=
\lambda_{pa}(r)\,L_{p\rightarrow a}
+
\lambda_{ap}(r)\,L_{a\rightarrow p}
+
\lambda_{\mathrm{cons}}(r)\,L_{\mathrm{cons}}.
\]

The full training objective is

\[
L
=
L_{\mathrm{sup}}
+
L_{\mathrm{KD}}
+
L_{\mathrm{RE}}
+
L_{\mathrm{couple}},
\]

where the new coupling loss is only an additional geometry-aware regularizer. It
does not replace the original detection loss, and it does not invalidate the
paper's decoupled-teacher logic.

A safe design is to let the dynamic weights satisfy

\[
\lambda_{pa}(r) \text{ nondecreasing in } r,
\qquad
\lambda_{\mathrm{cons}}(r) \text{ nondecreasing in } r,
\]

because elongated objects should receive stronger angle-sensitive regularization.

One simple example is

\[
\lambda_{pa}(r)=\alpha_0+\alpha_1(1+r^2),
\qquad
\lambda_{ap}(r)=\beta_0,
\qquad
\lambda_{\mathrm{cons}}(r)=\gamma_0+\gamma_1(1+r^2),
\]

with nonnegative coefficients.

---

## 6. Core Theorem: The Dynamic Coupling Upper-Bounds Geometry Error

### Theorem 1. Bidirectional coupling upper-bounds the aspect-ratio-aware geometry risk.

For any ground-truth box \(b=(\xi,\theta)\), coarse prediction
\(\hat b=(\hat\xi,\hat\theta)\), and auxiliary predictions
\(\tilde\xi = P(x,\hat\theta)\), \(\tilde\theta = A(x,\hat\xi)\), the following
inequality holds:

\[
G_r(b,\hat b)
\le
2L_{a\rightarrow p}
+
2(1+r^2)L_{p\rightarrow a}
+
2(1+r^2)L_{\mathrm{cons}}.
\]

Consequently, any dynamic weights satisfying

\[
\lambda_{ap}(r)\ge 2,
\qquad
\lambda_{pa}(r)\ge 2(1+r^2),
\qquad
\lambda_{\mathrm{cons}}(r)\ge 2(1+r^2)
\]

guarantee

\[
G_r(b,\hat b)\le L_{\mathrm{couple}}.
\]

#### Proof

By the triangle inequality in Euclidean space,

\[
\|\hat\xi-\xi\|_s^2
\le
2\|\hat\xi-\tilde\xi\|_s^2
+
2\|\tilde\xi-\xi\|_s^2.
\]

Likewise, by the triangle inequality for the wrapped angle distance,

\[
d_\Theta(\hat\theta,\theta)^2
\le
2d_\Theta(\hat\theta,\tilde\theta)^2
+
2d_\Theta(\tilde\theta,\theta)^2.
\]

Multiply the angular inequality by \(1+r^2\) and add the localization
inequality:

\[
\begin{aligned}
G_r(b,\hat b)
&=
\|\hat\xi-\xi\|_s^2
+
(1+r^2)d_\Theta(\hat\theta,\theta)^2 \\
&\le
2\|\hat\xi-\tilde\xi\|_s^2
+
2\|\tilde\xi-\xi\|_s^2 \\
&\quad
+
2(1+r^2)d_\Theta(\hat\theta,\tilde\theta)^2
+
2(1+r^2)d_\Theta(\tilde\theta,\theta)^2.
\end{aligned}
\]

Now substitute the definitions of \(L_{a\rightarrow p}\),
\(L_{p\rightarrow a}\), and \(L_{\mathrm{cons}}\). Since \(r\ge 1\), we also
have

\[
2\|\hat\xi-\tilde\xi\|_s^2
\le
2(1+r^2)\|\hat\xi-\tilde\xi\|_s^2.
\]

Therefore,

\[
G_r(b,\hat b)
\le
2L_{a\rightarrow p}
+
2(1+r^2)L_{p\rightarrow a}
+
2(1+r^2)L_{\mathrm{cons}},
\]

which proves the first claim. The second claim follows immediately if the
dynamic weights dominate the corresponding coefficients pointwise in \(r\).

#### Interpretation

This theorem is the cleanest mathematical statement for the proposed idea. It
does **not** say the new loss guarantees better mAP. It says:

- the coupled auxiliary loss upper-bounds an explicit geometry surrogate,
- the required angular weight grows with aspect ratio,
- therefore a dynamic aspect-ratio-aware coupling is more faithful to elongated
  box geometry than a fixed isotropic weighting.

---

## 7. Why Fixed Weights Are Less Appropriate for Elongated Objects

### Proposition 2. A fixed isotropic auxiliary weight under-penalizes angle error on elongated objects.

Suppose one uses a geometry-agnostic penalty

\[
L_{\mathrm{fixed}}
=
\bar\lambda_{pa} L_{p\rightarrow a}
+
\bar\lambda_{ap} L_{a\rightarrow p}
+
\bar\lambda_{\mathrm{cons}} L_{\mathrm{cons}}
\]

with constants \(\bar\lambda_{pa}, \bar\lambda_{ap}, \bar\lambda_{\mathrm{cons}}\)
independent of \(r\). Then there exists \(r^\star\) large enough such that
\(L_{\mathrm{fixed}}\) can no longer upper-bound \(G_r\) uniformly over
elongated boxes with aspect ratio \(r \ge r^\star\), unless the constants are
chosen so conservatively large that they become unnecessarily strong for nearly
square objects.

#### Reason

From Theorem 1, the minimal safe angular coefficients scale at least like
\(1+r^2\). A constant weight cannot match that growth uniformly in \(r\) unless
it is set to the worst-case maximum aspect ratio in advance. But doing so
over-weights the angular part on low-aspect-ratio objects and destroys the
desired adaptivity.

#### Interpretation

This proposition provides the main justification for making the coupling
weights dynamic rather than fixed.

---

## 8. Local IoU Interpretation

### Corollary 1. Local control of geometry surrogate implies local control of IoU degradation.

Assume predictions remain in a compact neighborhood of the ground-truth boxes
and object sizes are bounded away from zero. Then there exists a locally valid,
aspect-ratio-dependent constant \(C_{\mathrm{IoU}}(r)\) such that

\[
1-\mathrm{IoU}(b,\hat b)
\le
C_{\mathrm{IoU}}(r)\,\sqrt{G_r(b,\hat b)}.
\]

Combined with Theorem 1, this yields

\[
1-\mathrm{IoU}(b,\hat b)
\le
C_{\mathrm{IoU}}(r)\,
\sqrt{
2L_{a\rightarrow p}
+
2(1+r^2)L_{p\rightarrow a}
+
2(1+r^2)L_{\mathrm{cons}}
}.
\]

#### Interpretation

This corollary remains intentionally local. It is useful for explaining why the
proposed loss should matter for elongated boxes, but it should **not** be
promoted to a universal AP/mAP theorem.

---

## 9. What This New Theory Can Honestly Support

The derivation above can honestly support the following claims:

1. Elongated oriented objects are more sensitive to angular error.
2. This sensitivity enters the geometry surrogate through an aspect-ratio
   factor \(1+r^2\).
3. A bidirectional position-angle coupling admits a clean upper bound on that
   surrogate.
4. Dynamic aspect-ratio-aware weights are mathematically better aligned with
   the geometry than fixed isotropic weights.

It cannot honestly support the following stronger claims:

1. The method must improve mAP on every dataset.
2. The method must outperform all RE formulations.
3. The method is already validated by the current HRSC2016 experiments.
4. A specific weight function, e.g. \(1+r^2\), is uniquely optimal.

---

## 10. Safe Candidate Wording for the Paper

If this idea is later implemented and experimentally validated, a safe second
innovation sentence would be:

> We introduce an aspect-ratio-aware bidirectional coupling between
> position-conditioned angle estimation and angle-conditioned localization.
> The resulting dynamic auxiliary loss admits a direct upper bound on an
> elongated-object geometry surrogate whose angular term grows with aspect
> ratio, making the formulation particularly suitable for long oriented
> targets.

A safe theory paragraph would be:

> The key observation is that, for elongated oriented boxes, the geometric
> effect of angular error scales with aspect ratio. We therefore define a
> geometry surrogate in which the angular term is weighted by \(1+r^2\), and
> introduce two auxiliary routes: position-conditioned angle estimation and
> angle-conditioned localization. The corresponding dynamic coupling loss
> upper-bounds the geometry surrogate through a simple triangle-inequality
> argument. This provides a principled rationale for aspect-ratio-aware dynamic
> weighting without claiming universal AP improvement.

---

## 11. Practical Recommendation

If this is to become the actual second innovation of the paper, the safest path
is:

1. keep the current decoupling innovation unchanged,
2. present this coupling idea as a **new geometry-aware auxiliary module**,
3. implement it as an optional loss rather than rewriting the whole detector,
4. run at least a minimal HRSC2016 ablation on long objects before replacing
   the current RE-centered second innovation in the main manuscript.

Without that implementation step, this note is mathematically coherent, but it
is still a **proposal**, not yet the paper's proven contribution.
