---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.16.4
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# C2: an equivariant one-particle transformer with a variable number of tokens

:::{admonition} What you will learn
:class: tip
1. Why the project moved on from model B. B uses a fixed number of neighbours, its attention costs grow like
   $M^2$ per query point, and it gives up A0's picture of a sum of one-particle fields.
2. What a *variable number of tokens* means. Every particle inside a smooth cutoff is a token, and the cutoff
   scales with the mean particle spacing of the suspension (one value per case).
3. How C2 is built: a context transformer among particles, computed once per snapshot, and a one-particle
   field per token that can look at that particle's own neighbours. You will also see how it compares with
   A0 and B on DNS cases it never saw.
:::

:::{admonition} C2 is the architecture the project now pursues
:class: important
Model B ([Lesson 05f](05f_invariant_attention.ipynb)) showed that letting neighbours interact is what A0 is
missing. C2 keeps that lesson but puts the interactions in a different place: it keeps A0's picture of a sum of
one-particle fields and takes a variable number of tokens. In an exploratory study at fixed particle states it
was more accurate than B on all 48 DNS cases held out from training, at about ten times B's training cost. The rest of Part V still teaches
attention through model B, because B is the simplest way to see why interactions matter. C2 is where those ideas
lead.

This lesson describes research in progress (December 2026). The numbers are exploratory, on development
snapshots, and not yet in a paper. This page is reading only: it has no notebook.
:::

**Prerequisites:** [Lesson 02c](../part2_a0/02c_span_property.ipynb) (invariant coefficients times
$\mathbf x_{fj}$ and $\mathbf e_j$), [Lesson 05a](05a_shielding.ipynb) (shielding) and
[Lesson 05f](05f_invariant_attention.ipynb) (model B and its two symmetry rules).

## 1. Why move on from model B

Model B beat A0 by a wide margin on the DNS, and [Lesson 05f](05f_invariant_attention.ipynb) explained why:
B's attention lets the coefficients of neighbour $j$ depend on where the other neighbours sit, so B can
represent shielding. Three properties of B still made it the wrong long-term design.

**A fixed number of neighbours.** B always takes the $M = 96$ nearest particles. In a dense suspension
($\phi = 26.2\,\%$) those 96 all sit within about four diameters of the query point. In a dilute one
($\phi = 1.68\,\%$, only 64 particles in the box) "96 nearest" means every particle in the box. The same
setting means a different physical neighbourhood in every case. The 96th particle also switches on or off
abruptly as particles move. The PI asked for a model whose number of inputs is set by the physics instead.

**Attention that has to see the set it was trained on.** B's attention mixes all $M$ tokens of a query point.
Trained on one token set, it does not degrade gracefully when given fewer. A B with a 4 d radius cutoff, scored
with 28 % of its in-range particles removed, drops from 0.964 to 0.955; with a 5 d cutoff and about half or two
thirds removed, from 0.967 to 0.929 and 0.810. The one-particle model C (C2 without the probe) changed by at most
0.0002 with 28 % removed (Section 4). C2 itself has not been tested this way, and training B with randomly
dropped tokens is an untested alternative.

**Cost and interpretability.** Attention compares every pair of tokens, so B's cost per query point grows like
$M^2$. (C2's cost per query point grows like A0's, with the number of nearby particles, but in practice the
current C2 trains about ten times slower than B; see Section 5.) B's output is still
$\sum_j \alpha_j\mathbf x_{fj}+\beta_j\mathbf e_j$, but each $\alpha_j$ depends on all 96 neighbours of the
query point, so the clean A0 picture of one field per particle is gone.

## 2. A variable number of tokens

C2 replaces "the $M$ nearest" with "every particle within a radius $r_c$ of the query point":

$$
\mathbf u(\mathbf x) = \sum_{j:\;|\mathbf x-\mathbf r_j|<r_c} \mathrm{env}\!\left(|\mathbf x-\mathbf r_j|\right)
\,\mathbf F_j(\mathbf x),
$$

$$
\mathrm{env}(r) = 1 - 28u^6 + 48u^7 - 21u^8,\qquad u = r/r_c .
$$

The envelope is the polynomial cutoff used by DimeNet and NequIP {cite}`gasteiger2020dimenet,batzner2022nequip`
with $p = 6$. It equals 1 at $r = 0$, and its value, slope and curvature are all zero at $r_c$. Three things
follow.

- Particles beyond the cutoff contribute *exactly* zero, however many there are, so the answer does not depend
  on how the candidate list is padded or truncated.
- A particle that crosses the cutoff fades in or out. In the tests the jump in $\mathbf u$ shrinks like
  $\varepsilon^3$ as the particle moves within $\varepsilon$ of $r_c$.
- The number of tokens is whatever the physics puts inside the radius: 105 to 164 per query point in Case 13.

A fixed radius has its own problem: in a dilute case it would catch only a handful of particles. The research
study first tried a fixed 4 d decoder radius, and C2 then failed exactly in the dilute cases. The fix is to make
the radius follow the mean particle spacing $s$ of the case. Every cutoff in C2 is multiplied by

$$
\lambda = \mathrm{clip}\!\left(\frac{s}{s_{\text{ref}}},\,1,\,2.5\right),
\qquad s = \left(\frac{V}{N}\right)^{1/3},
$$

with $s_{\text{ref}}$ the spacing of the densest cases. That gives $\lambda = 1,\,1.25,\,1.67,\,2.5$ for
$\phi = 26.2,\,13.4,\,5.65,\,1.68\,\%$. The radius always reaches a fixed number of mean spacings, so the
expected number of tokens stays roughly constant across cases, except in the most dilute cases, where the radius
already reaches past half of the 64-particle periodic box and the token set is nearly all particles (see
Exercise 2). $\lambda$ is constant within a case, so the model
stays smooth there. The radial basis functions of particle-to-particle distances stretch with $\lambda$ too,
which means the model reads neighbour distances in units of the case's mean spacing.

Try the three rules on a toy slice of a suspension:

```{raw} html
:file: ../demos/tokens.html
```

Deep Sets {cite}`zaheer2017deepsets` explains why a sum over tokens works for any number of them: $f(X) =
\rho\left(\sum_{x\in X}\phi(x)\right)$ is the general permutation-invariant form for sets. A0 and C2's output
are Deep Sets with $\rho$ the identity. With $\rho$ the identity, as in A0, the sum cannot represent any term that
depends on two particles at once: that is the structural limit of [Lesson 05a](05a_shielding.ipynb). Wagstaff et al.
{cite}`wagstaff2019limitations` show that even with a learned $\rho$, a sum can need a very wide latent space.
C2 sidesteps both by letting each term see its particle's neighbourhood.

## 3. The architecture

C2 works in two stages.

**Stage 1, once per snapshot: a context for every particle.** Every particle $j$ attends to the particles
within $3\,\text{d}\cdot\lambda$ of it (40 to 73 neighbours in Case 13) through three layers of an
equivariant transformer. The attention logits carry a bias built from pair invariants, as in model B. Each
particle ends with a *context* $c_j = (h_j, \mathbf v_j)$ of 64 invariant scalars and 16 vectors. The context
does not depend on the query point, so it is computed once and reused for every query point of the snapshot.

**Stage 2, per query point: one field per token.** Every particle within $4\,\text{d}\cdot\lambda$ of the query
point is a token, and contributes one field $\mathbf F_j(\mathbf x)$. Without the probe (the model called C),
the field would depend on the query point only through its own offset $\mathbf x - \mathbf r_j$, as in A0,
and the neighbours would enter only through $c_j$. The *probe* adds the missing piece. It lets token
$(\mathbf x, j)$ attend over $j$'s own neighbours $k$ within $2.5\,\text{d}\cdot\lambda$, using
the geometry of the triangle $\mathbf x$, $\mathbf r_j$, $\mathbf r_k$:

- the lengths and angles of $\mathbf a = \mathbf x - \mathbf r_j$, $\mathbf b = \mathbf r_k - \mathbf r_j$
  and $\mathbf c = \mathbf x - \mathbf r_k$;
- where $k$ projects onto the line from $\mathbf r_j$ to $\mathbf x$, $t = \mathbf a\cdot\mathbf b/|\mathbf a|^2$,
  and how far $k$ sits from that line, $\rho_\perp$ (the $d_\perp$ of Lesson 05a);
- the dot products of $\mathbf e_j$ and $\mathbf e_k$ with these directions.

This is the information that would be needed to tell whether $k$ sits between particle $j$ and the query point,
like the occlusion geometry of the toy in [Lesson 05a](05a_shielding.ipynb). A decoder MLP then turns invariants into coefficients,
and the field is

$$
\begin{aligned}
\mathbf F_j(\mathbf x) = {} & \alpha_j(\mathbf x-\mathbf r_j) + \beta_j\,\mathbf e_j \\
& + \sum_{c=1}^{16}\gamma_{jc}\,\mathbf v_{jc} + \sum_{c=1}^{8}\delta_{jc}\,\mathbf w_{jc},
\end{aligned}
$$

where $\mathbf v_{jc}$ are $j$'s context vectors and $\mathbf w_{jc}$ the probe's output vectors.

```{raw} html
:file: ../demos/c2_layers.html
```

**Symmetry.** C2 obeys the two rules of model B. Learned maps see only invariants, and vectors come out only as
invariant coefficients times vectors that turn with the input. It is therefore exactly O(3)-equivariant,
reflections included, as well as invariant to translations and to relabelling the particles. The research code
checks all of this to round-off, together with the smooth entry at every cutoff and the padding invariance.
Unlike A0 and B, C2 can tilt a particle's field out of the plane of $\mathbf x - \mathbf r_j$ and $\mathbf e_j$,
through the neighbour-built vectors $\mathbf v_{jc}$ and $\mathbf w_{jc}$.

**Where the interactions live.** Model B lets the tokens of one query point attend to each other. C2 never does:
its output is a sum of one-particle fields, and each field can be plotted on its own. The interactions are
inside each field, through the particle's context and the probe. That is the A0 picture, with each particle
aware of its surroundings.

## 4. How it compares

The research study compared the models first on held-out snapshots of one simulation (Case 13; the A0 and B
rows there are the research pipeline's numbers from Lesson 05f, the others share one recipe). It then compared
A0, B and C2 under one training setup (the same data, input features, splits, recipe and $R^2$) on all 48 DNS
cases, each held out once from a model trained on the others. Tables 1–5 are at fixed particle states; table 6
tests self-consistent refinement.

```{raw} html
:file: ../demos/c2_results.html
```

Three readings:

- **A0 ≪ B < C2, on every unseen case.** Going beyond independent pairwise messages gives the big step,
  about +0.19 in $R^2$. C2's way of adding interactions gives a further +0.04, and it holds on all 48 cases.
- **A0's gap did not close with more neighbours or more parameters** (one seed each; the recipe was tuned for B
  and C, not for A0). That is consistent with the structural limit of [Lesson 05a](05a_shielding.ipynb): in a sum of
  independent pairwise terms, no particle's message can depend on the others. A0 also loses most in the dense
  cases, where neighbours interact most.
- **The probe's gain needs the query point.** In an ablation on Case 13 (3 seeds), removing every probe input
  that depends on $\mathbf x$ removed about 95 % of the probe's gain (+0.021 fell to +0.001): a summary of a
  particle's neighbourhood that is the same for every query point adds almost nothing. Removing only the explicit
  geometry ($t$, $\rho_\perp$ and two angles) cost just 0.002, because the network recovers it from the other
  query-dependent inputs. Seeing the neighbourhood *from the query point* is consistent with shielding-like
  effects, but that mechanism has not been shown.

Tables 5 and 6 above record what came next. A cheaper probe and a longer schedule bring C2 to 0.938. A periodic
far-field head, aimed at the hardest dilute Re 60 cases, adds a little more: 0.941. In the tests that were run
(frozen on Case 13 and one held-out split, trained on Case 13 only), self-consistent refinement, which helps A0 a
lot, gave C2 nothing.

## 5. Why C2, and what is still open

C2 is the architecture the project pursues because it:

- **meets the variable-token requirement**, with the number of inputs set by a physical, density-adaptive
  radius;
- **should degrade gracefully** when given fewer tokens than it was trained with (shown for its probe-free
  version C; not yet tested on C2);
- **keeps the one-particle picture** of A0 while representing interactions, so a single particle's field can be
  plotted on its own (interpreting those fields is still to be done);
- **is the most accurate model so far** at fixed particle states, better than B on all 48 unseen cases.

Still open:

- **Cost.** Training takes about ten times as long as B (2.6–2.75 h for the current versions against 0.28 h
  per run), mostly in the probe.
- **Long wakes.** Dilute suspensions at Re 60 remain the hardest regime for B and C2 (A0's hardest cells are
  the dense ones). C2's remaining error there is mostly a smooth field on the scale of the whole periodic box.
  The far-field head removed only about a tenth of it. That suggests, but does not show, that the missing
  information is the flow's history rather than something visible in a single snapshot. Testing that would
  need inputs from earlier times.
- **Inputs.** Like A0 and B, C2 takes each particle's slip direction $\mathbf e_j$ as an input.
- **Evidence.** All results are on development snapshots; the sealed test snapshots have not been used.

## Summary

- A *variable number of tokens* means each query point uses every particle inside a smooth cutoff. The
  envelope makes particles fade in and out, and contributions beyond the cutoff are exactly zero.
- Scaling every cutoff by $\lambda$, the case's mean spacing relative to the densest case, keeps the reach and
  the token count sensible from dense to dilute suspensions. Without it the one-particle model fails in dilute
  cases.
- C2 computes a context per particle once per snapshot, then sums one field per token. Each field sees its
  particle's context and, through the probe, that particle's neighbours as seen from the query point.
- It obeys the same two symmetry rules as model B and is exactly O(3)-equivariant.
- At fixed particle states, on 48 DNS cases held out from training (exploratory, 2 seeds), C2 reaches
  $R^2 = 0.936$, against 0.898 for B and 0.711 for A0 without refinement, and beats B on every case. A
  longer schedule and a periodic far-field head bring it to 0.941. In limited tests, self-consistent refinement
  did not help it.

## Exercises

1. **The envelope.** Show that $\mathrm{env}(u) = 1 - 28u^6 + 48u^7 - 21u^8$ satisfies $\mathrm{env}(1) =
   \mathrm{env}'(1) = \mathrm{env}''(1) = 0$. Why does a zero value alone not make a particle's entry smooth?
2. **Counting tokens.** In 3D, the expected number of particles within $r_c$ of a point is about
   $\frac{4}{3}\pi r_c^3 / s^3$. Show that with $r_c = r_0\lambda$ and $\lambda = s/s_{\text{ref}}$ this number
   does not depend on the case. Where does the clip at $\lambda = 2.5$ break this, and what happens in the
   dilute cases with only 64 particles?
3. **Why the query point matters.** A probe whose inputs do not depend on $\mathbf x$ gives every query point
   the same summary of particle $j$'s neighbourhood. Using the shielding toy of
   [Lesson 05a](05a_shielding.ipynb), explain why such a summary cannot say whether neighbour $k$ blocks $j$'s
   effect at a particular query point, and which of the probe's inputs can.

:::{admonition} Solution 1
:class: dropdown
$\mathrm{env}(1) = 1 - 28 + 48 - 21 = 0$. $\mathrm{env}'(u) = -168u^5 + 336u^6 - 168u^7$, so $\mathrm{env}'(1) =
0$. $\mathrm{env}''(u) = -840u^4 + 2016u^5 - 1176u^6$, so $\mathrm{env}''(1) = 0$. With a zero value but a
non-zero slope, the output would be continuous but its derivative would jump when a particle crosses the
cutoff. Gradients (for training, and for anything that differentiates the predicted flow) would then be
discontinuous. With value, slope and curvature all zero, a particle at distance $r_c - \varepsilon$ contributes
$O(\varepsilon^3)$.
:::

:::{admonition} Solution 2
:class: dropdown
$\frac{4}{3}\pi (r_0 s/s_{\text{ref}})^3 / s^3 = \frac{4}{3}\pi (r_0/s_{\text{ref}})^3$, independent of $s$.
The clip binds only if $s/s_{\text{ref}} > 2.5$; the most dilute DNS cases have $s/s_{\text{ref}} \approx 2.5$, so
they sit at the edge. With 64 particles in a $10\times20\times10$ d box, $r_c = 4\,\text{d}\times 2.5 = 10$ d
already reaches past half the box width, so the token set there is close to "all particles", as for B. Beyond
half the box, minimum-image distances wrap and a particle crossing that boundary makes the output jump, the
same limitation B has when $M \ge N$.
:::

:::{admonition} Solution 3
:class: dropdown
Whether $k$ shields $j$ at $\mathbf x$ depends on where $k$ sits relative to the segment from $\mathbf r_j$ to
$\mathbf x$, and that segment changes with $\mathbf x$. A query-independent summary is a fixed function of
$j$'s neighbourhood, so it gives the same answer for a query point behind $k$ and for one on the far side of
$j$. The probe's $t = \mathbf a\cdot\mathbf b/|\mathbf a|^2$ (where $k$ projects onto the segment) and $\rho_\perp$
(how far it sits from it, the $d_\perp$ of Lesson 05a) are the two coordinates of the toy's occlusion weight
written in [Lesson 05f](05f_invariant_attention.ipynb), Solution 2. In the research ablation, removing only these
explicit coordinates (with two angles) cost little, because the network recovers them from the other
query-dependent inputs; removing every $\mathbf x$-dependent input removed almost all of the probe's gain.
:::

## References

- M. Zaheer et al., *Deep Sets* {cite}`zaheer2017deepsets`: sums over set elements and why they handle any set
  size.
- E. Wagstaff et al., *On the limitations of representing functions on sets* {cite}`wagstaff2019limitations`:
  why a plain sum needs a wide latent space.
- J. Gasteiger, J. Groß and S. Günnemann, *Directional message passing for molecular graphs*
  {cite}`gasteiger2020dimenet`, and S. Batzner et al., *E(3)-equivariant graph neural networks for
  data-efficient and accurate interatomic potentials* {cite}`batzner2022nequip`: the smooth polynomial cutoff.
- J. Lee et al., *Set Transformer* {cite}`lee2019settransformer`, and V. G. Satorras et al., *E(n) equivariant
  graph neural networks* {cite}`satorras2021egnn`: attention on sets and invariant coefficients times relative
  vectors.
- MolSSI e3nn course {cite}`molssi_e3nn_course`, for scalars (`0e`) and vectors (`1o`).
