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
4. What the trained probe does with a neighbour: it weakens a particle's field in the "shadow" behind that
   neighbour, the shielding geometry of Lesson 05a, learned from DNS.
:::

:::{admonition} C2 is the architecture the project now pursues
:class: important
Model B ([Lesson 05f](05f_invariant_attention.md)) showed that letting neighbours interact is what A0 is
missing. C2 keeps that lesson but puts the interactions in a different place: it keeps A0's picture of a sum of
one-particle fields and takes a variable number of tokens. In an exploratory study at fixed particle states it
was more accurate than B on all 48 DNS cases held out from training, at about ten times B's training cost. The rest of Part V still teaches
attention through model B, because B is the simplest way to see why interactions matter. C2 is where those ideas
lead.

This lesson describes research in progress (December 2026). The numbers are exploratory, on development
snapshots, and not yet in a paper. This page is reading only: it has no notebook.
:::

**Prerequisites:** [Lesson 02c](../part2_a0/02c_span_property.md) (invariant coefficients times
$\mathbf x_{fj}$ and $\mathbf e_j$), [Lesson 05a](05a_shielding.md) (shielding) and
[Lesson 05f](05f_invariant_attention.md) (model B and its two symmetry rules).

## 1. Why move on from model B

Model B beat A0 by a wide margin on the DNS, and [Lesson 05f](05f_invariant_attention.md) explained why:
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
current C2 trains about ten times slower than B; see Section 6.) B's output is still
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

- Particles beyond the cutoff contribute *exactly* zero, however many there are, so the answer is invariant to correctly masked padding or removing candidates beyond the cutoff.
  Removing valid in-range particles (including context/probe neighbours) need not preserve the answer.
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
$\phi = 26.2,\,13.4,\,5.65,\,1.68\,\%$. Where the clip is inactive the radius reaches a fixed number of mean spacings, so the
expected number of tokens stays roughly constant. In the most dilute cases the clip saturates and the radius
already reaches past half of the 64-particle periodic box and the token set is nearly all particles (see
Exercise 2). $\lambda$ is constant within a case, so the model
stays smooth there. The radial basis functions of particle-to-particle distances stretch with $\lambda$ too,
which means the model reads neighbour distances in units of the case's mean spacing.

Try the three rules on a toy slice of a suspension:

```{raw} html
:file: ../demos/tokens.html
```

A sum over tokens is permutation-invariant for any token count when its terms shuffle with the tokens.
Deep Sets {cite}`zaheer2017deepsets` studies the form $f(X) = \rho\left(\sum_{x\in X}\phi(x)\right)$,
with representation conditions discussed in [Lesson 05d](05d_permutation.md). A0 has independent per-token
terms and an identity decoder, so it cannot represent cross-token terms at fixed input attributes
([Lesson 05a](05a_shielding.md)). C2 also sums its output terms, but those contextual terms depend on the
set, so it is not a strict independent-element Deep Sets encoder. Wagstaff et al.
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
like the occlusion geometry of the toy in [Lesson 05a](05a_shielding.md). A decoder MLP then turns invariants into coefficients,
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

The step-through below walks the same pipeline one block at a time. For each block it shows where you are in
the architecture, the maths at that block, and a picture of what it means physically.

```{raw} html
:file: ../demos/c2_steps.html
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
  and C, not for A0). That is consistent with the structural limit of [Lesson 05a](05a_shielding.md): in a sum of
  independent pairwise terms, no particle's message can depend on the others. A0 also loses most in the dense
  cases, where neighbours interact most.
- **The probe's gain needs the query point.** In an ablation on Case 13 (3 seeds), removing every probe input
  that depends on $\mathbf x$ removed about 95 % of the probe's gain (+0.021 fell to +0.001): a summary of a
  particle's neighbourhood that is the same for every query point adds almost nothing. Removing only the explicit
  geometry ($t$, $\rho_\perp$ and two angles) cost just 0.002, consistent with other query-dependent inputs retaining that information; the ablation alone does not
  establish how the network uses it. Section 5 shows what the trained probe does with a neighbour.

Tables 5 and 6 above record what came next. A cheaper probe and a longer schedule bring C2 to 0.938. A periodic
far-field head, aimed at the hardest dilute Re 60 cases, adds a little more: 0.941. In the tests that were run
(frozen on Case 13 and one held-out split, trained on Case 13 only), self-consistent refinement, which helps A0 a
lot, gave C2 nothing.

## 5. What the probe learns

Because C2's output is a sum of one-particle fields, the probe can be studied one particle at a time. Take a
particle $j$ and one of its probe neighbours $k$, and compute $\mathbf F_j(\mathbf x)$ twice: as the model does,
and with $k$ deleted from $j$'s probe list only. Every particle's context and every other neighbour stay the
same, so the difference is what the probe does with $k$. For a neighbour near the edge of the probe radius,
this is what happens when $k$ sits just outside it, a state the model sees in training. For close pairs it never
happens in training, so those numbers probe the model rather than a realistic configuration. The research study
made this comparison for every probe pair in three held-out snapshots of each of seven DNS cases. The model
studied is C2-fast with the far-field head (Table 5): its probe radius is $2.0\,\text{d}\cdot\lambda$ rather than
the $2.5\,\text{d}\cdot\lambda$ of Section 3, and it sums the probe's messages with a plain gate.

```{figure} ../_static/media/C2_probe_shadow/C2_probe_shadow.png
:width: 100%
:alt: Three panels. a, a yellow particle j with a red wake trailing below it and a teal neighbour k inside the wake. b, the change in j's field due to k, a blue band of weaker flow running past k, with contour lines of the probe weight concentrated just beyond k. c, curves of how much weaker j's field is behind k against distance from k's surface; Re 60 highest, falling from about 75 to 40 percent; Re 20 between about 40 and 57 percent; Re 10 close to the others right at k's surface but lowest, about 17 to 25 percent, beyond half a diameter; and a dotted near-side curve that falls from about 45 percent to near zero by one diameter.

**a**, one particle's field in a dilute Re 60 case, along its slip direction, with its wake trailing behind it
and a neighbour $k$ inside the wake. **b**, what $k$ changes: with $k$ in the probe list, $j$'s wake is weaker
in a band running past $k$; the contour lines show where the probe's weight on $k$ is large. **c**, all probe
pairs whose centres are less than 1.5 d apart: how much weaker $j$'s field is on the far side of $k$, as
$1 - \sum|\mathbf F_j|^2 / \sum|\mathbf F_j \text{ without } k|^2$ over the query points at each distance from
$k$'s surface. Re 60 is the mean of four concentrations, with a band over those cases and a second training seed
for two of them; Re 10 is the mean of two concentrations with their range; Re 20 is one case. The dotted curve is
the Re 60 mean on $k$'s near side, facing $j$.
```

Four readings:

- **A shadow.** On the far side of $k$ as seen from $j$, $j$'s field is weaker. Here "behind $k$" means beyond
  $k$ on the line from $j$ through $k$, whatever the slip direction: the effect changes little with $j$'s own slip
  direction, so it is not a wake effect, even though panel a happens to show $k$ in $j$'s wake. At Re 60 the field
  is about 60 to 70 % weaker in energy (roughly 40 % in amplitude) half to one diameter from $k$'s surface, and
  still about 40 % weaker (30 to 50 %) at 2.5 d, the furthest distance tested. On $k$'s near side, beyond one
  diameter, it is barely changed. This is the geometry of the shielding rule in [Lesson 05a](05a_shielding.md): a particle
  between $j$ and the query point weakens $j$'s contribution there. C2 was given the inputs to express such a
  rule ($t$, $\rho_\perp$ and the angles of Section 3), but not the rule itself.
- **A surface correction.** Within about 0.3 d of $k$'s surface, $j$'s field is weaker on every side of $k$,
  including the near side (dotted curve), as if $j$'s flow were being stopped at $k$'s surface. (For more distant
  pairs in the dilute Re 10 and 20 cases, the field right on $k$'s near face is stronger instead.)
- **It depends on Re, not on concentration.** For neighbours at the same separation, more than about half a
  diameter behind $k$, the shadow is about the same from $\phi = 1.7\,\%$ to $26\,\%$ at Re 60 (about 60 to 67 %
  at 0.7 to 1.2 d), and weaker at Re 20 (about 42 %) and Re 10 (about 25 %). Closer to $k$'s surface, where the
  surface correction also acts, this ordering does not hold. Pooled over all pairs, dense cases look stronger only
  because their neighbours are closer.
- **Mostly collective in dilute suspensions.** Every particle has about 17 probe neighbours. Over a particle's
  whole field (not just the local shadow behind one neighbour), removing them one at a time adds up, in the dilute
  cases, to less than a tenth of the effect of removing all of them at once. That last test is artificial, since
  no particle ever has an empty list, but it suggests the neighbours act together.

:::{admonition} A statement about the model, not the flow
:class: warning
These maps show what the trained network computes. They do not show that real flow is shielded the same way,
and the study did not test that. They were measured on C2-fast with the far-field head (probe radius
$2.0\,\text{d}\cdot\lambda$ and a plain gated sum, Table 5), on one held-out split, three snapshots per case, with a
second training seed for two cases. Deleting a very close neighbour is the least natural version of the test,
and close neighbours carry the largest effects.
:::

## 6. Why C2, and what is still open

C2 is the architecture the project pursues because it:

- **meets the variable-token requirement**, with the number of inputs set by a physical, density-adaptive
  radius;
- **should degrade gracefully** when given fewer tokens than it was trained with (shown for its probe-free
  version C; not yet tested on C2);
- **keeps the one-particle picture** of A0 while representing interactions, so a single particle's field can be
  plotted on its own, and read (Section 5);
- **is the most accurate model so far** at fixed particle states, better than B on all 48 unseen cases.

Still open:

- **Cost.** Training takes about ten times as long as B (2.6–2.75 h for the current versions against 0.28 h
  per run), mostly in the probe.
- **Long wakes.** Dilute suspensions at Re 60 remain the hardest regime for B and C2 (A0's hardest cells are
  the dense ones). C2's remaining error there is mostly a smooth field on the scale of the whole periodic box.
  The far-field head removed only about a tenth of it. A follow-up test with earlier snapshots found that
  this leftover error forgets within one to three time units, and that the particles' recent slip does not
  predict it. Even the true past flow, fitted linearly, would add only about 0.001 to the 48-case mean, so this
  line of work is closed for now. (That is the gain of the tested linear fit, not an upper bound on what nonlinear history models could achieve
  or a guarantee of their test performance. Given the small observed gain, it is not a priority.)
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
- Removing one neighbour from a particle's probe list shows what the trained probe does: it weakens that
  particle's field in the shadow behind the neighbour, more at higher Re, and corrects it near the neighbour's
  surface. This describes the model, not proof of how real flow behaves.

## Exercises

1. **The envelope.** Show that $\mathrm{env}(u) = 1 - 28u^6 + 48u^7 - 21u^8$ satisfies $\mathrm{env}(1) =
   \mathrm{env}'(1) = \mathrm{env}''(1) = 0$. Why does a zero value alone not make a particle's entry smooth?
2. **Counting tokens.** In 3D, the expected number of particles within $r_c$ of a point is about
   $\frac{4}{3}\pi r_c^3 / s^3$. Show that with $r_c = r_0\lambda$ and $\lambda = s/s_{\text{ref}}$ this number
   does not depend on the case. Where does the clip at $\lambda = 2.5$ break this, and what happens in the
   dilute cases with only 64 particles?
3. **Why the query point matters.** A probe whose inputs do not depend on $\mathbf x$ gives every query point
   the same summary of particle $j$'s neighbourhood. Using the shielding toy of
   [Lesson 05a](05a_shielding.md), explain why such a summary cannot say whether neighbour $k$ blocks $j$'s
   effect at a particular query point, and which of the probe's inputs can.
4. **Reading the probe.** Section 5 deletes neighbour $k$ from particle $j$'s probe list instead of deleting
   particle $k$ from the snapshot. What else would change if $k$ were removed from the snapshot, and why would
   that comparison no longer isolate what the probe does? For which neighbours is deleting $k$ from the probe list
   alone closest to something the model has seen in training?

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
written in [Lesson 05f](05f_invariant_attention.md), Solution 2. In the research ablation, removing only these
explicit coordinates (with two angles) cost little, because the network recovers them from the other
query-dependent inputs; removing every $\mathbf x$-dependent input removed almost all of the probe's gain.
:::

:::{admonition} Solution 4
:class: dropdown
Removing $k$ from the snapshot also deletes $k$'s own field $\mathbf F_k$. It changes the contexts of the
particles near $k$, because $k$ is one of the particles each context layer attends to within
$3\,\text{d}\cdot\lambda$ (and over three layers the change spreads further), and $k$ drops out of the probe list
of every particle near it, not just $j$'s. The predicted flow near $k$ would then change for many reasons at once.
Deleting $k$ only from $j$'s probe list keeps all of that fixed, so the difference in $\mathbf F_j$ is due to
$j$'s probe alone. For a neighbour near the edge of the probe radius, this is close to a state seen in training,
because the probe's weight on $k$ fades smoothly to zero at that radius. For a close neighbour it is not: in
training, such a neighbour is never missing from the list while it is present everywhere else. That is why
Section 5 warns that deleting close neighbours is the least natural version of the test.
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
