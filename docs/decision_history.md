# Conservative flux learning for Burgers' equation

## Project development and computational decisions

The project investigates whether a learned spatial flux improves a coarse
numerical scheme and whether the benefit remains useful when diffusion is
treated implicitly. Development proceeded from a notebook experiment to a
modular implementation, an audit of executed results, a direct computational
study, a revision that requires noise-robust time steps, and a separate test of
generalization to an unseen viscosity. Historical observations and the final
experimental protocol are identified separately throughout this record.

## 1. Define the question before selecting the comparison

The initial objective was to combine a learned spatial correction with
semi-implicit diffusion. Explicit diffusion can impose a time step proportional
to the square of the cell width. The central question was whether spatial
learning could retain its accuracy benefit without removing the useful
time-step advantage of implicit diffusion.

The learned component was therefore placed inside a conservative spatial
discretization, rather than used as a complete black-box time-step predictor.
Explicit Euler, semi-implicit Euler and backward Euler supplied three versions
of the same basic experiment. Their time order was kept first order, so the
comparison concerns the treatment of terms in time rather than a change in
formal temporal order.

The model equation is the periodic, unforced viscous Burgers equation on a
domain of length one:

$$u_t+\partial_x(u^2/2)=\nu u_{xx},\qquad \nu>0.$$

The three viscosities are 0.005, 0.02 and 0.12. They range from relatively
transport-dominated behavior to stronger diffusive smoothing. The main horizon
is 0.32. The comparison tests new initial-profile shapes at viscosities already
represented in training; it does not test generalization to unseen viscosities.

## 2. Generate the data from a resolved numerical solution

No external dataset was required. Each profile is generated from four random
sine and cosine modes. For each profile seed, independent standard normal
coefficients are divided by the mode number raised to 1.3:

$$q(x)=\sum_{m=1}^{4}\left[a_m\sin(2\pi m x)+b_m\cos(2\pi m x)\right].$$

$$a_m=\xi_m/m^{1.3},\quad b_m=\eta_m/m^{1.3},\quad \xi_m,\eta_m\sim N(0,1).$$

The oscillation amplitude is drawn uniformly from 0.65 to 1.0 and the mean is
drawn uniformly from -0.08 to 0.08. The implemented initial profile is

$$u_0(x)=\mu+A\,q(x)/Q,\qquad Q=\max_{j=0,\ldots,8191}|q(j/8192)|.$$

The dense 8,192-point normalization keeps amplitudes comparable while allowing
different shapes, signs, gradients and means. The decay of Fourier coefficients
reduces the dominance of the highest initial modes. Four modes provide varied
smooth initial conditions whose evolution can subsequently steepen. This is
a specific sampling family, not an unrestricted sample of all Burgers data.

One seed defines one continuous initial function. The same function is evaluated
on every reference resolution and at all three viscosities. Independent initial
states are not drawn separately on the coarse and fine grids. Reusing a profile
across viscosities also means that the three viscosity cases do not count as
three independent shape samples.

The reference solver uses 512 Fourier nodes, a reference step of 0.0003125,
and fourth-order exponential time differencing, ETDRK4. Fourier modes above
the two-thirds cutoff are removed from the nonlinear product. Linear diffusion
is handled through exponential factors. These choices provide a resolved,
high-order reference separate from the coarse first-order integrators.

For the linear diffusion part alone, each Fourier coefficient evolves by a
known exponential multiplier:

$$\widehat u_{\kappa}(t+\Delta t)=e^{-\nu\kappa^2\Delta t}\widehat u_{\kappa}(t).$$

Here kappa is a Fourier wave number. ETDRK4 combines these linear factors with
fourth-order treatment of the nonlinear term; the complete nonlinear solution
is still a numerical approximation whose resolution must be checked.

States and total fluxes are stored every 0.00125, giving 257 stored times from
zero through 0.32. The reference total flux includes both transport and diffusion:

$$J=u^2/2-\nu u_x.$$

The coarse unknowns are cell averages, not point samples. Fourier integration
over each cell produces those averages. Reference flux labels are evaluated at
the coarse cell faces. When several coarse meshes were investigated, smaller
cells were re-averaged in blocks and their matching boundary fluxes were selected.
The final direct study uses one common 32-cell mesh.

This construction keeps the numerical unknown and training target consistent:
the rate of change of an average is the difference between the flux through its
left and right boundaries. Simply sampling fine-grid nodal values would not
represent the same quantity.

$$\bar u_i=\frac{1}{h}\int_{x_i}^{x_{i+1}}u(x)\,dx.$$

## 3. Establish a conservative baseline flux

The initial implementation used a fixed-speed Rusanov advective flux with
speed 1.25, together with centered physical diffusion:

$$F_R(L,R)=\frac{L^2+R^2}{4}-\frac{a}{2}(R-L),\qquad a=1.25.$$

The numerical rationale was to start from a simple dissipative flux with a
fixed coefficient and an easily checked derivative. The coefficient is above
the nominal initial-profile amplitudes. It is not a stability guarantee for a
learned rollout that may leave the range represented by the reference data.

The learned correction was added at cell faces. Differences of face fluxes
cancel when summed around the periodic domain, so total mass is preserved
algebraically. Centered diffusion was retained to isolate its implicit or
explicit treatment in the time integrator. Conservation alone does not imply
an entropy inequality, accuracy, boundedness or nonlinear stability.

## 4. Keep the three time schemes directly comparable

Let S denote the advective rate including the optional learned correction and
let D denote the centered linear diffusion matrix. The three updates are

$$U^{n+1}=U^n+\Delta t\,[S(U^n)+DU^n].$$

$$(I-\Delta tD)U^{n+1}=U^n+\Delta t\,S(U^n).$$

$$U^{n+1}=U^n+\Delta t\,[S(U^{n+1})+DU^{n+1}].$$

These are explicit Euler, semi-implicit Euler and backward Euler, respectively.
The semi-implicit scheme solves physical diffusion at the new state, while
transport and the neural correction remain explicit. It therefore removes
the restriction caused by explicitly stepping physical diffusion, but can still
be restricted by the other terms.

For periodic constant-coefficient diffusion, the semi-implicit linear system is
diagonal in Fourier space and is solved by FFT. Backward Euler solves a nonlinear
equation with damped Newton iterations. Its residual is checked; an implicit
scheme is not assumed to complete successfully merely because it is implicit.
Right-hand-side calls, network calls, linear solves and Newton iterations are
retained as work counts in addition to wall time.

For the semi-implicit solve, define B as the old state plus the explicit
advective-and-learned update. Each discrete Fourier coefficient is then divided
by a positive diffusion factor:

$$\widehat U_k^{n+1}=\frac{\widehat B_k}{1+4\nu\Delta t\sin^2(\pi k/N)/h^2}.$$

This is a linear solve for the new diffused state, not an explicit evaluation
of diffusion at the old state. The FFT is simply an efficient way to perform
that solve on the chosen periodic grid.

## 5. Train a shared spatial network first

Each interface receives six neighboring coarse cell averages and the logarithm
of viscosity. Periodic indexing supplies the neighbors at the domain boundary.
The architecture is a 7-32-32-1 multilayer perceptron with tanh hidden activations.
Its parameter count is

$$ (7\cdot32+32)+(32\cdot32+32)+(32\cdot1+1)=1345.$$

The target is the reference total face flux minus the total coarse baseline
flux, including its centered diffusive contribution:

$$r^*=J_{ref}-\left[F_{base}(U_i,U_{i+1})-\nu\frac{U_{i+1}-U_i}{h}\right].$$

Consequently, the target corrects the discrepancy in the complete coarse flux.
It is not a direct label for the next state, and it is not restricted to an
advective correction alone. In the semi-implicit scheme, this learned residual
still belongs to the explicitly evaluated part.

Input means, input standard deviations, target mean and target standard
deviation are fitted using training data only. The network minimizes the
mean-squared error of normalized flux corrections. Validation data select the
checkpoint but do not determine normalization. Training uses Adam with learning
rate 0.003, batch size 2,048 and 200 epochs.

Supervised training samples every eighth stored time, or every 0.01. There are
33 sampled times per trajectory. The original split used 12 training shapes,
four validation shapes and four test shapes. At three viscosities this gives
36, 12 and 12 trajectories. The original training set supplied 38,016 interface
examples. These spatial and temporal examples are correlated; they are not
38,016 independent experiments.

No coarse time integrator enters shared pretraining. Its purpose is to identify
a spatial correction independently of a particular time scheme. The same
frozen weights can then be used by all three integrators.

## 6. Investigate solver-specific training

Solver-specific adaptation was introduced to test whether the learned flux
should be adapted to the numerical solver through which it is deployed. Each
of the three adapted networks started from exactly the same shared pretrained
weights. This was intended to avoid evaluating one solver with a network
optimized mainly for another solver's behavior.

Adaptation started from reference states, rolled the chosen coarse solver over
a physical window of length 0.02, and compared its endpoint with the reference
endpoint. An additional flux loss anchored the model to the supervised task:

$$\mathcal L_s=\mathcal L_{endpoint,s}+10^{-4}\mathcal L_{flux}.$$

The endpoint error was normalized by the standard deviation of training states.
All solvers received identical pre-generated profile indices and start times.
The physical window was matched, but the internal steps differed:

| Scheme | Adaptation steps | Updates within a window of 0.02 |
|---|---|---|
| Explicit | 0.00125, 0.0025 | 16, 8 |
| Semi-implicit | 0.005, 0.01, 0.02 | 4, 2, 1 |
| Fully implicit | 0.005, 0.01, 0.02 | 4, 2, 1 |

Adaptation used 100 optimization updates, batches of four trajectories, Adam
at learning rate 0.0004, and gradient clipping at norm one. Validation occurred
every 20 updates. The initial checkpoint was eligible, so adaptation was not
forced to replace the shared model when its own validation loss deteriorated.

For backward Euler, derivatives were obtained from the converged implicit
equation rather than by differentiating through Newton's stopping rule. With
the old state held fixed, the relevant relation is

$$\frac{\partial V}{\partial\theta}=(I-\Delta t J_R(V))^{-1}\Delta t\,\partial_\theta R(V).$$

Selected finite-difference checks supported the implemented derivatives.
These checks tested particular directions and parameters, not every possible
state or weight.

## 7. Convert the notebook into reusable modules

The object-oriented conversion, recorded on 20 November 2026, separated
configuration, reference generation, spatial operators, solvers, training,
experiments, plotting and model loading. This made numerical components
inspectable and reusable without changing the intended mathematical comparison.
The original source and its accompanying explanations remain preserved.

## 8. Examine the executed pilot before making final choices

The pilot supplied on 27 November 2026 used one training seed, 32 coarse cells,
the three viscosities and four test shapes. It scored the relative norm over
all cells and the eight noninitial times 0.04, 0.08, up to 0.32:

$$E=\frac{\|U-U_{ref}\|_F}{\|U_{ref}\|_F}.$$

Equivalently, the numerator and denominator are sums of squared cell-and-time
entries, followed by one square root:

$$E=\left[\frac{\sum_{i,j}(U_{ij}-U_{ref,ij})^2}{\sum_{i,j}U_{ref,ij}^2}\right]^{1/2}.$$

The initial state was excluded. This metric is one norm across space and time,
not an average of independently normalized errors at each time. Steps were
selected using validation before test comparisons. The primary target was 10%.
Completion and meeting the target were treated as different conditions.

The audit first checked whether reference resolution or derivatives could
explain the observed differences. The largest reported reference state change
under refinement was about 1.16e-11; the largest flux change was about 2.20e-10.
The checked spatial Jacobian discrepancy was about 9.14e-11, and the largest
checked training-gradient discrepancy was about 8.02e-9. These were far smaller
than the rollout errors. Exported schedules and selected error summaries also
reconciled with the individual records.

At the 10% threshold, adapted semi-implicit integration was approximately 1.35,
2.55 and 9.91 times faster than adapted explicit Euler across the three
viscosities. The corresponding step ratios were 1, 2 and 8. The low-viscosity
runtime difference therefore did not establish a time-step advantage. All
such values describe the pilot and its implementation, not a universal rate.

The selected shared checkpoint was epoch 199, with normalized validation flux
MSE about 0.000652. This supervised flux loss is a different quantity from the
relative state error measured after autonomous time integration.

The most important training result appeared at the smallest tested step,
0.000625. The shared network had lower test errors than every solver-specific
adapted network. The semi-implicit comparison was:

| Viscosity | Shared median error | Adapted median error | Adapted/shared error ratio |
|---|---|---|---|
| 0.005 | 0.617% | 1.971% | 3.19 |
| 0.020 | 0.237% | 1.991% | 8.41 |
| 0.120 | 0.179% | 1.437% | 8.04 |

Nevertheless, adaptation reduced its own short-window validation loss by
approximately 7.18%, 29.18% and 13.78% for explicit, semi-implicit and fully
implicit integration. The selected adaptation updates were 20, 80 and 100,
respectively. A lower adaptation objective therefore did not establish
a uniformly more accurate spatial model or autonomous rollout.

## 9. Defer solver-specific networks for the present study

The audit suggested that adaptation could compensate for a time scheme's
finite-step error while changing the spatial approximation. For a fixed
network, total rollout error can be separated conceptually into temporal error
relative to its semidiscrete system and modeling error relative to the reference.
Those vector errors can partially cancel.

The pilot was consistent with this explanation but did not prove it. Its
smallest tested step was not an independently converged semidiscrete solution.
Other difficulties were also present: adaptation used short windows rather
than the complete autonomous horizon, its step sets differed across solvers,
and deployment sometimes used larger steps than adaptation had seen.

The decision was to abandon solver-specific networks for now and retain the
shared network. This is a scope decision for the present project, not a claim
that solver-specific training is generally ineffective. It makes the current
question identifiable: changing the integrator no longer also changes the
learned spatial operator. One frozen network is shared by the three schemes
within each independent fitting seed. The original adaptation code, losses
and results remain available as historical evidence.

## 10. Focus the comparison on improvement of the elementary schemes

MUSCL was initially included as a conventional reconstruction control. Its
pilot results showed that a successful conventional method could be competitive;
for example, at viscosity 0.02 it had lower median error and lower recorded
runtime than the adapted semi-implicit method. Those observations are retained.

The final objective is narrower: assess how learning changes the selected
elementary schemes, rather than benchmark the project against highly developed
reconstruction methods. MUSCL was therefore removed from the active experiment.
This avoids introducing a simultaneous change in reconstruction and comparing
an elementary learned scheme with a different class of spatial method.

The controlled comparison now switches the network on or off while keeping the
Godunov flux, mesh, physical problem and time integrator fixed. The old
fixed-speed Rusanov schemes remain identifiable unlearned reference cases.
Removing MUSCL does not negate its historical results, and the final study
does not claim superiority over advanced numerical methods.

Additional conventional 64- and 128-cell experiments were considered in an
expanded implementation. The final direct study returns to the common 32-cell
mesh so that the main computational question remains easy to interpret. The
512-node reference is retained. No asymptotic mesh-convergence or learned
mesh-transfer claim is made from this single coarse resolution.

## 11. Change the baseline flux after examining its dissipation

The fixed-speed Rusanov flux adds a second-difference dissipative term. On the
original 32-cell mesh, its added coefficient is

$$\nu_{num}=\frac{ah}{2}=0.01953125.$$

This is about 3.91, 0.98 and 0.16 times the respective physical viscosities.
The initial flux therefore supplied substantial extra diffusion, particularly
in the lowest-viscosity case. Large gains relative to that baseline could partly
reflect correction of its numerical dissipation.

The main flux was changed to the exact scalar Godunov flux for Burgers' equation.
For increasing left/right states it uses the minimum physical flux over their
interval; for a shock it uses the maximum. This follows the exact scalar Riemann
solution and needs no fixed artificial-dissipation coefficient:

$$G(L,R)=\min_{v\in[L,R]}v^2/2\quad\hbox{when }L\le R.$$

$$G(L,R)=\max_{v\in[R,L]}v^2/2\quad\hbox{when }L>R.$$

The mesh, first-order reconstruction and three time schemes remain unchanged.
This is a flux choice within the elementary schemes, not the introduction of
a higher-order reconstruction method. No local-wave-speed Lax-Friedrichs
control is included. The old global-speed Rusanov flux remains an unlearned
ablation so the baseline change can be observed on matching new profiles.

Changing the baseline changes the correction target. The final networks are
therefore trained again with Godunov-based targets and training normalization;
the old Rusanov-trained weights are not inserted unchanged into the new scheme.
The learned correction can still alter stability. Godunov's unlearned numerical
properties do not automatically transfer to the combined learned flux.

## 12. Strengthen sampling without complicating the computation study

The final sampling uses 32 training shapes, 16 validation shapes and 64 new
final test shapes. At the three viscosities this gives 96, 48 and 192 reference
trajectories. Five fitting seeds repeat training on the same dataset. With 33
sampled times and 32 faces, the supervised training set has 101,376 examples.

| Role | Final profile seeds | Independent shapes |
|---|---|---|
| Training | 0-31 | 32 |
| Validation | 100-115 | 16 |
| Final testing | 2000-2063 | 64 |

The original test profiles 200-203 are not reused as final confirmation cases.
The final test set is separated from model and step selection. A profile reused
at several viscosities remains one shape, and repeated times or faces are not
counted as additional independent experiments.

The direct study reports means, medians, standard deviations, worst errors,
pass counts and paired profile differences. Fitting seeds are shown separately.
Ordinary approximate 95% intervals for mean profile differences are provided:

$$\bar d\pm t_{0.975,n-1}\frac{s_d}{\sqrt n}.$$

The sample size here is 64 profile shapes after within-profile timing averaging.
These intervals condition on one fitted network and are not simultaneous claims
across every scheme and viscosity. The formula is exact under independent
normal differences and otherwise an approximation for the mean. The
implementation is checked against a manual calculation and the NIST definition.

Standard deviation describes differences between profile cases. Dividing it
by the square root of the number of profiles gives the standard error used to
describe uncertainty in their mean. These are different quantities, and timing
repeat noise is reported separately from differences between physical profiles.

The larger experiment improves the basis for assessing variability. Increasing
the number of cases does not itself establish a statistically significant
improvement. The final presentation remains a computational study; no advanced
resampling or hypothesis-testing layer is required to interpret its raw results.

## 13. Freeze a simple step-selection rule

The candidate coarse steps are 0.04 divided by 1, 2, 4, 8, 16, 32 and 64. A
candidate must complete and achieve at most 10% relative error on every
validation profile. The largest qualifying step is frozen for each method and
viscosity before testing. A missing schedule is recorded explicitly rather
than described as a divergence of every candidate.

This rule directly exposes the number of steps needed to satisfy the stated
accuracy requirement. It does not claim to solve a global runtime optimization
problem, particularly for backward Euler where Newton work can vary with step
size. Actual runtime and work counts are measured after selection. A common
error threshold also does not imply equal achieved errors.

This accuracy-only rule was later found to admit a step that was accurate only
on smooth initial data. Section 18 records the amended rule, which also requires
a stable response to a small initial noise.

## 14. Measure timing by repeated, paired computations

Final timing uses all 64 test profiles and five measured repetitions per
profile. An untimed accuracy rollout also warms up the method. Method order
is shuffled within every repetition, limiting systematic execution-order bias.
The same physical initial profile and viscosity are used on both sides of a
paired comparison.

The timed task begins with prepared initial tensors. It includes state cloning,
time stepping, numerical safety checks and observation snapshots. Reference
error calculations, training, plotting and file writing are outside the timer.
The study uses CPU execution, one thread and double precision. Hardware and
software details are recorded alongside the actual configuration.

Repeated measurements are first averaged within each profile. Their standard
deviation describes repeat noise. Differences between the 64 profile means
describe variation with input shape. The five repetitions are not five new
physical samples, and the same unlearned measurements are not relabeled as
independent baselines for each fitted network.

## 15. Use direct perturbations and longer autonomous runs for stability evidence

A perturbation is a small change to the initial cell averages, not noise added
at every step. Sine, alternating grid-scale and seeded random patterns have
their mean removed and are normalized to maximum absolute value one. They are
scaled by 1e-6 or 1e-4 times the larger of one and the initial maximum magnitude.

Each perturbed rollout is paired with an unperturbed rollout using the same
network, scheme, step and viscosity. Zero mean preserves the mass class. The
measured gain is

$$A(t)=\frac{\|U^{pert}(t)-U(t)\|_2}{\|U^{pert}(0)-U(0)\|_2}.$$

Its initial value is one. Growth measures sensitivity; growth above one alone
does not prove a numerical defect. These tests use four designated final
profiles at each viscosity and retain failed pairs explicitly.

The same selected methods are extended autonomously to time 0.96, without
reference-state resets. Absolute RMSE, mass and energy are recorded. Absolute
errors are useful as the unforced solution decays. Coarse energy is compared
with coarse reference energy, since cell-average energy is not identical to
the continuous integral. Matrix-product stability diagnostics are left outside
the final direct study. The retained experiments provide measured robustness,
not a proof of unconditional nonlinear stability.

## 16. Adopt data-and-training payback as the cost calculation

The accounting decision for this computational study is to measure the time
required to generate fitting data and train one shared network, then determine
how many uses are needed to recover that initial cost against an unlearned
scheme. The initial cost is

$$T_0=T_{data}+T_{train}.$$

Data time includes the training and validation reference datasets. Training
time includes feature and target construction, training-only normalization,
optimization and validation checkpoint selection. Final test reference data are
evaluation data, not preparation for fitting the deployed network.

Let T_U and T_L be the measured mean unlearned and learned rollout times. The
mean saving is

$$\Delta T=T_U-T_L.$$

When the saving is positive, the preparation cost is recovered after

$$M_{payback}=\max\left(1,\left\lceil\frac{T_0}{\Delta T}\right\rceil\right).$$

The derivation compares T_0 + M T_L with M T_U. If preparation costs 30 time
units and each learned rollout saves two, the payback count is 15 rollouts.
Fourteen do not yet recover the cost. This elementary example is an independent
unit check of the implementation.

If the learned method is not faster, no finite payback is reported. If either
method fails the stated accuracy requirement, payback at that requirement is
not asserted. A difference in accuracy is not hidden by an apparently favorable
time ratio.

The payback count is a direct estimate from the measured mean times. It is not
a guarantee about every future batch of simulations; repeated timing and the
profile-level intervals show the uncertainty in the observed saving.

The corresponding unlearned Godunov scheme isolates learning within the chosen
scheme. The original unlearned Rusanov scheme is also identified explicitly;
that comparison includes both the baseline-flux change and learning. The same
accounting formula is used for both. The full cost of the shared model actually
trained across viscosities is used. Each table row describes repeated use of
one model; costs are not added across alternative rows or across training seeds.

## 17. Retain a clear implementation and preserve earlier evidence

The active implementation has a short sequence: data generation, shared
training, validation, final accuracy and timing, direct stability checks, and
table/figure generation. Each stage is a named method. Partial outputs can be
reused only with the same numerical code, configuration and recorded runtime
environment. The actual profile cases, time measurements and failures are saved.

The original implementation and supplied results, the previously prepared
complete project and a byte-exact download of the GitHub repository before the
direct study replaced its layout were kept in the repository until version 3.2.
They were then removed from the working tree so that the repository contains
only the current study; they remain unchanged in its Git history. Historical
numbers are not relabeled as final-study results.

| Component | Final decision | Reason |
|---|---|---|
| Burgers model and viscosity values | Kept | Retain the physical question and regimes |
| Resolved Fourier reference and averaging | Kept | Supply consistent state and flux labels |
| Three elementary time schemes | Kept | Isolate explicit versus implicit treatment |
| Shared 1,345-parameter network | Kept | Hold the spatial model fixed across schemes |
| Solver-specific adaptation | Deferred | Avoid confounding spatial and temporal fitting |
| MUSCL | Removed from active study | Focus on improvement within elementary schemes |
| Main Rusanov flux | Changed to Godunov | Examine learning without a fixed large dissipation term |
| Original unlearned Rusanov schemes | Kept as controls | Retain the original reference comparison |
| Local-wave-speed control | Excluded | Keep the flux comparison narrowly defined |
| Additional 64/128-cell coarse studies | Deferred | Retain one common coarse grid |
| Five fits and 64 final shapes | Added | Describe fitting and profile variability |
| Five timing repetitions | Added | Reduce repeat noise and expose variability |
| Direct perturbation/longer-rollout checks | Kept and clarified | Observe sensitivity and autonomous behavior |
| Noise check in step selection | Added | Reject steps that are accurate only because smooth data hide growth |
| Advanced statistical and tangent layers | Omitted | Keep the computation and interpretation direct |
| Data-and-training payback | Adopted | Measure recovery of the specified initial cost |

## 18. Require a noise-robust step after the complete run

After the complete study of 27 November 2026 had been executed, its frozen
schedules were compared with the paired perturbation measurements of Section 15.
One selection was inconsistent with a stable time step. Explicit Euler at
viscosity 0.02 had been frozen at step 0.02, for the unlearned scheme and for
all five learned models. On the four designated test profiles, initial changes
of 1e-6 and 1e-4 grew by factors of 25 to 45 for the learned models and about
97 for the unlearned scheme by time 0.32. Every other selected step stayed at
or below 1.8.

The accuracy-only rule of Section 13 could not detect this. A frozen-coefficient
von Neumann analysis of the unlearned scheme, with upwind transport and explicit
centered diffusion, requires

$$c+2d\le 1,\qquad c=\frac{|u|\Delta t}{h},\qquad d=\frac{\nu\Delta t}{h^2}.$$

At viscosity 0.02 and step 0.02, d is 0.41, so the step is stable only where the
local speed is below about 0.28. The initial cell averages reach maximum speeds
of 0.60 to 1.03. Their smooth shapes contain almost no grid-scale content, so
the growing modes start at round-off level, and the decaying solution later
returns to the stable speed range. The clean rollouts therefore met the 10% target, with mean
test errors of about 3.3% learned and 5.7% unlearned, and even the clean
extension to time 0.96 remained accurate. The defect appeared only when the
initial state was changed.

A stable solver gives a solution very close to the clean one when a little noise
is added. The step rule was amended to test exactly this property. Every
complete validation rollout is repeated from the same initial state plus seeded
zero-mean Gaussian noise whose norm is 0.1% of the state norm. The same noise
vector is used for all methods, steps and viscosities of a profile. The
perturbation gain over the eight observation times must not exceed 10 on any
validation profile, in addition to the original completion and 10% accuracy
requirements:

$$G=\max_{k=1,\ldots,8}\frac{\|\tilde U(t_k)-U(t_k)\|_2}{\|\xi\|_2}\le 10.$$

A noise of 0.1% of the state norm may therefore move the rollout by at most 1%,
one tenth of the accuracy budget. Before adoption, the check was run on the
existing networks and validation profiles only. It reproduced the original
validation errors on the new machine to 2e-13 and gave the following evidence:

| Evidence | Measured worst gain |
|---|---|
| Resolved reference, identical initial cell-average noise | 0.32-0.77 |
| Stable candidates meeting the accuracy target | at most 0.83 |
| Stable candidates failing the accuracy target | at most 2.7 |
| Accurate candidates with a growing mode | 29-55 |
| Other candidates with a growing mode | 15.5-3,136 or breakdown |

The reference row uses the band-limited function whose exact cell averages equal
the coarse noise, integrated by the 512-node ETDRK4 solver. The PDE damps this
noise at every viscosity. The gain at 0.1% noise agreed with the gain at 0.001%
noise within 3.6%, whereas 1% noise produced nonlinear differences of up to
about 30%; 0.1% is therefore small enough to measure linear sensitivity and far
above round-off. Every gain limit from 0.83 to 28.9 gives the same frozen
schedules, so the selected steps do not depend on the precise value 10.

The amendment changed six of the 63 schedules. Explicit Euler at viscosity 0.02
moves from step 0.02 to step 0.01 for the unlearned scheme and every learned
model; its worst validation gain becomes about 0.6. The accuracy-only step,
recorded beside each selected step, equals the previous schedule everywhere.
At the new step, the unlearned scheme passes all 64 test profiles instead of 62,
with mean error 5.2% and worst error 8.2%. The learned models reach mean errors
of about 1.5% and worst errors below 3.9%, with rollouts of about 4.1 ms against
2.1 ms unlearned. This comparison is now accuracy-eligible: learning reduces the
mean error by about 3.6 percentage points but makes the rollout slower, so it has
no payback. The post-selection perturbation gain at that step falls from 25-97
to 1.0, meaning that the perturbations only decay. The largest remaining test gain, 1.80 for learned semi-implicit integration
at viscosity 0.005, occurs for the smooth sine pattern, which the resolved
reference itself amplifies to 1.35 through compression at steepening fronts.

The step rule is part of the numerical source, so the complete study was
executed again from an empty folder: reference data, five network fits,
validation, final testing, repeated timing, perturbation checks and summaries.
All stages ran on one machine, so data generation, training and rollout times
in the payback calculation are measured consistently. The refitted networks
selected the same epochs and agree with the previous weights to about 2e-14.
Outside the six changed schedules, every test accuracy entry agrees with the
previous run to about 1e-14; rollout times on this processor are about 24%
lower. Of the 90 payback comparisons, none has a finite payback, 15 have no
positive saving and 75 lack an accuracy-eligible comparison. The previous
executed study remains in the repository's Git history and its numbers are not
reported as current results.

## 19. Verification and interpretation

Independent checks cover known Godunov Riemann problems, conservation, spatial
Jacobians, the three discrete update equations, model checkpoint reuse, an
analytic Cole-Hopf reference solution, ordinary mean intervals and the payback
calculation. Failed observations are tested explicitly so they cannot silently
disappear from a summary. The noise check is tested for a zero-mean, correctly
scaled and reproducible noise, for the gain definition, for detection of an
explicit diffusion step whose clean rollout completes despite violating the
stability limit, and for rejection of an accurate but noise-unstable step.

The current execution record is retained with the source hash, exact settings,
stage-completion record, training losses, raw case results and individual timing
repetitions. The final computation is distinct from the reduced verification
configuration. The completed-study status and numerical tables are the evidence
for any reported outcome; anticipated improvement is not substituted for data.

The final interpretation separates accuracy improvement, time-step advantage,
runtime improvement and recovery of preparation cost. These need not occur
together. The study concerns the specified profiles, viscosities, coarse grid
and implementation. It does not establish superiority over advanced schemes,
zero failure probability, unseen-viscosity generalization or a global stability
theorem.

## 20. Test generalization to an unseen viscosity with a dimensionless network

Section 19 leaves generalization to an unseen viscosity open. On the fixed grid,
the scaling below sends solutions to solutions, and the closure target y of a
face stencil s then scales exactly:

$$(u,\nu,t)\mapsto(au,\ a\nu,\ t/a),\qquad y(as,\ a\nu)=a^2\,y(s,\nu),\qquad a>0.$$

A flux network respects this symmetry by construction if it sees only the
stencil's shape and the local cell Reynolds number:

$$F_\theta=U^2\,g_\theta\left(\frac{s}{U},\ \log\frac{Uh}{\nu}\right),\qquad U=\max_j|s_j|.$$

The main-study network instead receives the raw stencil and the logarithm of the
viscosity, and must learn the dependence from three viscosities.

A separate experiment in `experiments/dimensionless_network/` trains this
formulation, the main-study formulation and a relative-error variant on
viscosities 0.005 and 0.12 only, with the main study's data, network, optimizer,
budget and seeds. All of them, the unlearned scheme and the main-study networks
are tested on the 64 final profiles at all three viscosities, with explicit
Euler rollouts at the main study's smallest step. The complete study's code and
results are unchanged by it.

At the held-out viscosity 0.02 the dimensionless network's median rollout error
is 0.41% (dimensional network trained on the same data: 2.72%; unlearned scheme:
5.01%; main-study network, which saw 0.02: 0.13%). Its face-flux error is 0.094
against 1.20 for the dimensional network, and it is better on every test profile
and with every training seed. At the training viscosities it costs some
accuracy: the median rollout error rises from 0.34% to 0.40% at viscosity 0.005
and is unchanged at 0.18% at viscosity 0.12. The result rests on a single
held-out viscosity and one draw of training profiles, so it supports a
statement about viscosity 0.02 rather than a general one. The exact setup, the
statistical assessment and a design for stronger evidence are in
`reports/held_out_viscosity_experiment.pdf`.

## Source record and method references

The original data generator and initial training implementation
(`legacy/original_project/burgers/reference.py` and
`legacy/original_project/burgers/training.py`) and the supplied pilot metadata,
adaptation costs, small-step errors and controls (`legacy/results_2026-11-27/`)
are available in the repository's Git history before version 3.2. Current
numerical definitions are in `burgers/config.py`, `burgers/spatial.py`,
`burgers/solvers.py`, `burgers/training.py`, `burgers/noise.py`,
`burgers/study.py` and `burgers/summary.py`, and for the held-out-viscosity
experiment in `experiments/dimensionless_network/dimensionless.py`.

The following primary sources support the numerical and statistical methods:

- Ketcheson, LeVeque and del Razo, Riemann Problems and Jupyter Solutions,
  Burgers chapter: https://www.clawpack.org/riemann_book/html/Burgers.html
- Bar-Sinai et al. (2019), Learning data-driven discretizations for partial
  differential equations: https://doi.org/10.1073/pnas.1814058116
- Ascher, Ruuth and Wetton (1995), Implicit-Explicit Methods for Time-Dependent
  Partial Differential Equations: https://doi.org/10.1137/0732037
- NIST, Confidence Limits for the Mean:
  https://itl.nist.gov/div898/handbook/eda/section3/eda352.htm
- SciPy, t distribution:
  https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.t.html
