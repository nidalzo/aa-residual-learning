# Mathematical explanations from the original notebook

These sections are preserved from the supplied notebook. Recorded results and conclusions refer to its original execution, not automatically to a new run of this Python project. References to notebook cells or displayed output describe the original notebook.


---

# Does a learned flux keep its benefit when diffusion is treated implicitly?

**An executed, controlled Burgers experiment based on the attached proposal**  
Georges B. Rizkallah and Nidal Zorkot · Experiment prepared November 16, 2026

We want to answer two different questions:

1. Does learning improve accuracy when we change the time integrator?
2. At the **same accuracy requirement**, does learned semi-implicit integration cost less than both learned explicit integration and ordinary semi-implicit integration?

The second question is stronger. A method can take larger steps and still lose on runtime because evaluating its network is expensive.

The primary comparison contains the proposal's six configurations: explicit, semi-implicit and implicit, each without learning and with its own solver-adapted network. A second comparison uses **one shared, solver-independent network** with all three integrators. This checks whether an observed effect comes from the time integrator or from adapting the network. A classical MUSCL spatial reconstruction is an additional control against an unnecessarily weak spatial baseline.

This is a reproducible **pilot experiment**, not evidence for all Burgers problems or for Navier–Stokes. The complete code, executed tables, failure counts and figures are included. All written explanations are ordinary notebook Markdown cells. No code cell displays Markdown.

**Reading order.** Setup → reference grids and averaging → reference checks → flux learning → solver equations → hand calculation → solver-specific training → validation → test comparisons → interpretation and next steps.

**Software.** Python with NumPy, SciPy, pandas, Matplotlib, PyTorch and threadpoolctl. Everything runs on CPU; there are no external datasets. The notebook can be read with its existing outputs, or rerun from top to bottom. Local CSVs and trained weights are produced only at the end.

---

## 1. The equation, unknowns and fixed experimental choices

On a periodic interval of length one, solve

$$u_t+\partial_x\left(\frac{u^2}{2}\right)=\nu u_{xx},\qquad x\in[0,1),\quad 0\leq t\leq0.32.$$

Here $u$ is the evolving field and $\nu>0$ is viscosity. The total physical flux is

$$J(u)=\frac{u^2}{2}-\nu u_x,\qquad u_t=-\partial_xJ.$$

The coarse solver stores **cell averages**, not values at the cell centers:

$$U_i(t)=\frac1h\int_{ih}^{(i+1)h}u(x,t)\,dx,\qquad h=1/32.$$

The initial profiles are sums of four random sine/cosine modes. Their nonconstant amplitude is between 0.65 and 1, and their mean is between −0.08 and 0.08. Therefore the fixed Rusanov speed $a=1.25$ is larger than every initial characteristic speed $|u|$. A larger speed adds numerical dissipation; we hold it fixed across methods. The exact viscous PDE obeys a maximum principle, but a learned numerical method need not.

We split by **entire initial profile**: 12 training, 4 validation and 4 test profiles, each run at three viscosities. All viscosities of a given profile stay in the same split. Thus a test profile cannot appear in training at another viscosity. This gives 36/12/12 trajectories, not 60 independent profile shapes.

The primary accuracy target is 10% relative space-time error. We also report 5% and 20% targets. All three thresholds and the time-step grid are fixed here, before inspecting results.

Precisely, for independent $a_k,b_k\sim\mathcal N(0,k^{-2.6})$,

$$q(x)=\sum_{k=1}^4[a_k\sin(2\pi kx)+b_k\cos(2\pi kx)],\qquad
u_0(x)=m+A\frac{q(x)}{\max_{x\in G_{8192}}|q(x)|},$$

where $A\sim\operatorname{Uniform}(0.65,1)$, $m\sim\operatorname{Uniform}(-0.08,0.08)$ and $G_{8192}$ is a dense normalization grid. Reusing the same coefficients at every reference resolution makes the initial condition identical in the refinement tests.


---

## 2. How the reference grids and coarse averages are made

There are three spatial levels to distinguish:

| Level | Representation | Purpose |
|---|---|---|
| Reference solution | 512 periodic Fourier nodes $x_j=j/512$ | Resolve the PDE accurately |
| Fine reference cells | Integrals over $[j/512,(j+1)/512]$ | Convert the nodal solution into cell averages |
| Coarse comparison cells | 32 cells, each containing 16 fine cells | Supply the targets for every coarse solver |

The fine cell width is $h_f=1/512$ and the coarse width is $h=16h_f$. If $v_j$ denotes a fine **cell average**, conservative averaging is simply

$$\bar U_i=\frac1{16}\sum_{j=16i}^{16i+15}v_j.$$

This is an integral identity:

$$\frac1h\int_{ih}^{(i+1)h}u\,dx
=\frac{h_f}{h}\sum_{j=16i}^{16i+15}\frac1{h_f}\int_{jh_f}^{(j+1)h_f}u\,dx.$$

It preserves total mass: $h\sum_i\bar U_i=h_f\sum_jv_j$. Taking every 16th grid value would **not** compute a cell average. Averaging point samples is only a quadrature approximation; below we first integrate the Fourier interpolant over each fine cell.

The small diagram uses four fine cells per coarse cell to keep the numbers readable. The actual experiment uses sixteen.

---

### 2.1 From Fourier nodal values to fine cell averages

Write the Fourier interpolant as $u(x)=\sum_k\widehat u_ke^{ikx}$, with $k=2\pi m$ for integer mode $m$. Integrating one mode gives

$$\frac1{h_f}\int_{jh_f}^{(j+1)h_f}e^{ikx}\,dx
=e^{ik(j+1/2)h_f}\operatorname{sinc}\left(\frac{kh_f}{2}\right),$$

where $\operatorname{sinc}(z)=\sin(z)/z$ and its value at zero is one. Therefore we multiply each Fourier coefficient by a phase shift and a sinc factor, perform an inverse FFT, and average consecutive groups of 16. NumPy's `sinc(s)` means $\sin(\pi s)/(\pi s)$, which explains the $2\pi$ in the code.

### 2.2 How the fine reference solution advances in time

The Fourier equation separates linear diffusion from nonlinear transport:

$$\frac{d\widehat u_k}{dt}=L_k\widehat u_k+\mathcal N_k(\widehat u),\qquad
L_k=-\nu k^2,\quad \mathcal N_k=-\frac{ik}{2}\widehat{u^2}_k.$$

We use fourth-order exponential time differencing, **ETDRK4**, for the reference only. It treats the factor $e^{\Delta t L_k}$ exactly and approximates the nonlinear contribution with four stages. This avoids requiring an extremely small explicit diffusion step on the 512-point grid. It is a different, higher-order reference method, not one of the three coarse methods being compared. The reference time step is $0.0003125$; snapshots are stored every $0.00125$.

Products can produce Fourier modes that the grid cannot represent. We retain only modes $|m|<N_f/3$ before differentiating the nonlinear flux: the standard two-thirds de-aliasing rule. Both the reference equation and the stored interface flux use the same projection. The refinement audit below checks whether the remaining reference error is small enough.

For completeness, the four-stage recurrence used in the code is

$$\begin{aligned}
a_n&=E_2v_n+Q\mathcal N(v_n),\\
b_n&=E_2v_n+Q\mathcal N(a_n),\\
c_n&=E_2a_n+Q[2\mathcal N(b_n)-\mathcal N(v_n)],\\
v_{n+1}&=Ev_n+f_1\mathcal N(v_n)+2f_2[\mathcal N(a_n)+\mathcal N(b_n)]+f_3\mathcal N(c_n),
\end{aligned}$$

with $E=e^{\Delta t L}$, $E_2=e^{\Delta t L/2}$. The code evaluates $Q,f_1,f_2,f_3$ by the contour formulas of [Kassam and Trefethen (2005)](https://people.maths.ox.ac.uk/trefethen/fourth-order.pdf). The complex mean avoids cancellation in expressions such as $(e^z-1)/z$ near $z=0$; these are numerical coefficients, not learned quantities.

### 2.3 Which reference flux supplies a coarse cell?

For coarse cell $i$, take the reference total flux at its **right face** $x=(i+1)h$, denoted $J^{\mathrm{ref}}_i$. Do not average all the fine fluxes inside that coarse cell. Integrating the conservation law gives

$$\frac{d\bar U_i}{dt}=-\frac{J^{\mathrm{ref}}_i-J^{\mathrm{ref}}_{i-1}}h.$$

Adjacent coarse cells share the same boundary flux. The periodic right face at $x=1$ is the face at $x=0$. The modulo indexing in the code enforces this.

---

## 3. Audit the reference before training

Calling a solution “fine” does not make it reliable. We compare the 512-point reference against 1024 points with half the reference time step on **every test trajectory**. Separate space-only and time-only checks are also made on one training and one test profile at each viscosity. We check the coarse state targets and the interface flux labels.

This is a refinement check, not a proof of the exact PDE error. For this pilot, state differences must be below $5\times10^{-4}$ and flux differences below $5\times10^{-3}$. The state gate is 1% of our strictest 5% comparison target. We also verify the exact discrete identity between averaging the spectral rate and differencing the stored coarse-face fluxes. A failed gate stops the notebook before training.

---

**Recorded result.** Across all 12 test trajectories, doubling the reference grid and halving its time step changes the averaged state by at most **1.16e-11** in relative space-time norm. The largest corresponding relative flux-label change is **2.20e-10**. Both pass the stated gates by a wide margin. The restriction-versus-face-flux identity agrees to $2.00\times10^{-15}$.

This supports using these reference states and labels for a percent-level comparison. It does not establish a rigorous error bound against the exact continuum solution.

---

## 4. What the network learns

For an interface between cells $i$ and $i+1$, our shared spatial baseline is the Rusanov flux plus centered diffusion:

$$F_i(U)=\frac{U_i^2+U_{i+1}^2}{4}-\frac a2(U_{i+1}-U_i),$$
$$J_i^{c}(U,\nu)=F_i(U)-\nu\frac{U_{i+1}-U_i}{h}.$$

The reference is averaged **before** evaluating this coarse flux. The supervised target is

$$r_i^*=J_i^{\mathrm{ref}}-J_i^c(\bar U,\nu),\qquad
J_i^{\mathrm{learned}}=J_i^c+r_{\theta,i}.$$

Because this is a correction to the **total** flux, it can correct coarse diffusion as well as transport and numerical dissipation. In the semi-implicit method, standard linear diffusion is implicit but the learned flux correction is explicit. Consequently the correction might introduce a new time-step restriction. That possibility is part of the experiment.

### 4.1 Architecture

At each interface the network sees

$$z_i=(U_{i-2},U_{i-1},U_i,U_{i+1},U_{i+2},U_{i+3},\log\nu).$$

Indices wrap periodically. The same network is applied at every interface, giving translation equivariance on the periodic grid. Its architecture is

$$7\ \longrightarrow\ 32\ \xrightarrow{\tanh}\ 32\ \xrightarrow{\tanh}\ 1,$$

or, explicitly,

$$h_1=\tanh(W_1\widetilde z+b_1),\quad
h_2=\tanh(W_2h_1+b_2),\quad
r_\theta=\mu_r+\sigma_r(W_3h_2+b_3).$$

Input standardization $\widetilde z=(z-\mu_z)/\sigma_z$ and output scaling use **training data only**. There are

$$7(32)+32+32(32)+32+32(1)+1=1,345$$

trainable parameters. There is no time step or solver label in the input. The grid is fixed, so this model is not claimed to transfer to other resolutions.

### 4.2 Stage A: solver-independent training

We minimize normalized flux MSE on training snapshots:

$$\mathcal L_{\mathrm{flux}}(\theta)=\frac1M\sum_{m=1}^M
\left(\frac{r_\theta(z_m)-r_m^*}{\sigma_r}\right)^2.$$

No explicit, semi-implicit or implicit coarse step appears in this loss. Only the accurate reference supplies labels. Thus this stage depends on the reference generator, but **not on any comparison integrator**. We train for 200 epochs with Adam, batch size 2048 and learning rate 0.003, retaining the smallest validation flux loss. We do not select a checkpoint using test data.

The resulting model is the shared-network control and the common starting point for three later adaptations.

**What Adam changes.** It updates weights using moving averages of the loss gradient $g_t$: $m_t=0.9m_{t-1}+0.1g_t$ and $v_t=0.999v_{t-1}+0.001g_t^2$. After dividing by $1-0.9^t$ and $1-0.999^t$ to remove startup bias, its step is $\theta_{t+1}=\theta_t-\eta\widehat m_t/(\sqrt{\widehat v_t}+10^{-8})$, component by component. PyTorch computes $g_t$ by the chain rule through the network. The validation checkpoint, not the last optimizer step, determines the final weights.


---

## 5. The three coarse solvers solve these equations

Define the transport rate, diffusion rate and learned rate correction by

$$A_i(U)=-\frac{F_i(U)-F_{i-1}(U)}h,$$
$$D_i(U)=\nu\frac{U_{i+1}-2U_i+U_{i-1}}{h^2},\qquad
C_{\theta,i}(U)=-\frac{r_{\theta,i}(U)-r_{\theta,i-1}(U)}h.$$

Without learning, set $C_\theta=0$. With learning, retain it. Each family has the same first-order time accuracy, avoiding a comparison between different time orders.

| Method | Equation for one step | Work in the step |
|---|---|---|
| Explicit / forward Euler | $U^{n+1}=U^n+\Delta t[A(U^n)+D(U^n)+C_\theta(U^n)]$ | Evaluate the current rates |
| Semi-implicit / IMEX Euler | $(I-\Delta t D)U^{n+1}=U^n+\Delta t[A(U^n)+C_\theta(U^n)]$ | Evaluate transport/correction, then solve linear diffusion |
| Implicit / backward Euler | $U^{n+1}-U^n-\Delta t[A(U^{n+1})+D(U^{n+1})+C_\theta(U^{n+1})]=0$ | Solve a nonlinear equation, including the network |

Here $D$ also denotes the matrix of the linear diffusion operator. Fully implicit learning evaluates the network at the unknown **new** state; freezing the network at the old state would give a different method.

### 5.1 The linear diffusion solve

On a periodic uniform grid, Fourier modes are eigenvectors of $D$. For mode $m$,

$$\lambda_m(D)=-\frac{4\nu}{h^2}\sin^2\left(\frac{\pi m}{N}\right),\qquad
\widehat U^{n+1}_m=\frac{\widehat b_m}{1-\Delta t\lambda_m(D)}.$$

One FFT, division and inverse FFT solve the semi-implicit system. There is no iterative linear-solver tolerance for this step. Its cost is included in runtime.

### 5.2 The nonlinear implicit solve

For $R=A+D+C_\theta$, set $G(V)=V-U^n-\Delta tR(V)$. Newton's method is

$$[I-\Delta t R'(V^{(k)})]p^{(k)}=-G(V^{(k)}),\qquad
V^{(k+1)}=V^{(k)}+\alpha p^{(k)}.$$

We start at $V^{(0)}=U^n$ and halve $\alpha$, if necessary, until the residual decreases. The maximum is 20 Newton iterations. We require $\|G\|_\infty\leq10^{-11}(1+\|U^n\|_\infty)$; otherwise the run is recorded as failed. We solve dense 32-by-32 systems because this is a small pilot, not an optimized large-grid implementation.

The network derivative uses the ordinary chain rule and $\tanh'(s)=1-\tanh^2(s)$. For example,

$$\frac{\partial r_\theta}{\partial z}
=\sigma_r W_3\operatorname{diag}(1-h_2^2)W_2
\operatorname{diag}(1-h_1^2)W_1\operatorname{diag}(\sigma_z^{-1}).$$

Only six nearby state values affect each interface. The code assembles those local derivatives into the rate Jacobian and checks them against finite differences.

### 5.3 Conservation and failure rules

For every method, summing interface differences gives zero:

$$h\sum_i C_{\theta,i}=0,\quad h\sum_i A_i=0,\quad h\sum_iD_i=0.$$

Thus mass is conserved up to rounding and the nonlinear residual. Conservation alone does not imply stability. A run fails if the nonlinear solve fails, a nonfinite value appears, or $\max_i|U_i|>5$. A complete run can still miss the accuracy target; it is not counted as successful at that target.

`simulate` uses the same initial coarse averages and evaluation times for all methods. No reference values are injected during a rollout.

---

## 6. A numerical step we can calculate by hand

This deliberately small **four-cell semidiscrete test** checks the time-step arithmetic. It is not an accuracy result for our 32-cell PDE experiment.

Let $h=1/4$, $\nu=0.1$, $a=1.25$, $\Delta t=0.02$ and

$$U^0=(1,0,-1,0).$$

For example, averaging fine averages $(1.2,0.8,0.2,-0.2,-0.8,-1.2,-0.2,0.2)$ in pairs gives exactly this coarse state. We first turn learning off to isolate the integrators.

The four advective interface fluxes are

$$F=(0.875,0.875,-0.375,-0.375).$$

For the first face, $F_0=(1^2+0^2)/4-(1.25/2)(0-1)=0.875$. Differencing these fluxes gives $A(U^0)=(-5,0,5,0)=-5U^0$. Centered diffusion gives $D(U^0)=(-3.2,0,3.2,0)=-3.2U^0$. Thus $R(U^0)=-8.2U^0$.

**Explicit:**

$$U^1=U^0+0.02(-8.2U^0)=0.836U^0=(0.836,0,-0.836,0).$$

**Semi-implicit:** the explicit right-hand side is $(1-0.02\cdot5)U^0=0.9U^0$. On this mode, $I-\Delta tD$ multiplies by $1+0.02\cdot3.2=1.064$. Therefore

$$U^1=\frac{0.9}{1.064}U^0\approx0.84586466U^0.$$

**Implicit:** the state stays in the form $bU^0$ because the quadratic advective terms cancel on this four-cell pattern. Hence

$$b=1-0.02(8.2)b,\quad b=\frac1{1.164}\approx0.85910653.$$

The exact solution of this particular semidiscrete trajectory is $U(t)=e^{-8.2t}U^0$. Comparing with it checks time integration only, not spatial error relative to the continuum PDE. All four-cell sums are zero.

**How a learned correction changes the arithmetic.** Suppose an illustrative network supplies interface corrections $r=(0.10,-0.05,0.02,-0.07)$. These values are chosen just for this hand calculation; they are not measured network predictions. Their rate correction is

$$C=-\frac1{0.25}(0.17,-0.15,0.07,-0.09)=(-0.68,0.60,-0.28,0.36).$$

Adding $0.02C$ to the explicit result gives $(0.8224,0.012,-0.8416,0.0072)$, whose sum is still zero. In semi-implicit integration this correction enters the explicit right-hand side before solving diffusion. In fully implicit integration it must be **recomputed at the new state inside Newton**.

---

## 7. Stage B: adapt one copy to each solver

The proposal did not prescribe a training architecture. We make the distinction explicit:

| Model | Training loss uses a coarse time solver? | Weights used in testing |
|---|---|---|
| Shared spatial model | No | The same weights with all three solvers |
| Explicit-adapted model | Yes, explicit steps | Only with explicit integration |
| Semi-implicit-adapted model | Yes, semi-implicit steps | Only with semi-implicit integration |
| Implicit-adapted model | Yes, fully implicit steps | Only with implicit integration |

Each adaptation starts from exactly the same pretrained weights. We reuse the same 100 batches of four training trajectories and start times. Every training window has physical duration $W=0.02$, so all solvers see the **same start/end states**. They take different numbers of internal steps:

| Solver | Adaptation step sizes | Steps per 0.02 window |
|---|---|---|
| Explicit | 0.00125, 0.0025 | 16, 8 |
| Semi-implicit | 0.005, 0.01, 0.02 | 4, 2, 1 |
| Implicit | 0.005, 0.01, 0.02 | 4, 2, 1 |

The explicit choices respect the baseline combined stability bound in all three viscosity groups. The other integrators are trained at larger steps appropriate to their intended use. We equalize **updates, batch size and physical data windows**, not floating-point work or wall time. The table reports each adaptation's actual cost. This is a stated training policy, not proof that each network has been optimally tuned.

For solver $s$, let $\Phi_{s,\theta}^{W}$ denote its sequence of steps over the window. Minimize

$$\mathcal L_s=\frac{\|\Phi_{s,\theta}^{W}(\bar U(t))-\bar U(t+W)\|_2^2}{BN\sigma_U^2}
+10^{-4}\mathcal L_{\mathrm{flux,anchor}}.$$

Here $B=4$, $N=32$ and $\sigma_U$ is the training-state standard deviation. The small flux anchor discourages abandoning the original spatial task. We use Adam with learning rate 0.0004 and clip gradient norm at one. Validation checks occur at updates 0, 20, …, 100; update zero is eligible, so an unsuccessful adaptation can retain the shared model.

The validation windows use unseen profiles at the same fixed start times and the appropriate step-size set. Their endpoint loss selects the checkpoint. No test trajectory is used. **No network is claimed to be time-step independent after this adaptation**: it may partly compensate its solver's time error. This is why the shared spatial control remains necessary.

### 7.1 Differentiating the implicit step without differentiating a stopping rule

For a converged implicit step $V-U-\Delta tR_\theta(V)=0$, take a small differential:

$$[I-\Delta t R'_{\theta}(V)]\,dV=dU+\Delta t\,\partial_\theta R_\theta(V)\,d\theta.$$

This equation supplies the training derivative of the converged numerical equation. We first solve for $V$ to tolerance, then use the same linear matrix to propagate derivatives. In code, the expression

$$V-J^{-1}[V-U-\Delta tR_\theta(V)],\qquad J=I-\Delta tR'_\theta(V),$$

has this derivative when $V$ and $J$ from the converged numerical solve are held fixed during that derivative. Its forward residual correction is negligible because Newton has converged. This avoids teaching the network an arbitrary fixed number of Newton iterations. We compare the resulting gradients against finite differences of an actual network weight before adapting.

---

**Recorded result.** Each solver selected an adapted checkpoint rather than update zero:

| Solver | Selected update | Reduction in its validation endpoint loss |
|---|---:|---:|
| Explicit | 20 | 7.2% |
| Semi-implicit | 80 | 29.2% |
| Implicit | 100 | 13.8% |

These percentages compare each model with its own shared starting point on the same solver's validation windows. The absolute losses across solvers use different internal step sizes, so they are not a ranking of overall solver quality. The full test rollouts below decide whether this short-window improvement is useful.

---

## 8. Validation fixes the time step before testing

For each solver, learning choice, viscosity and accuracy target, evaluate all seven candidate time steps on the four validation profiles. Every step lands exactly on the common evaluation times $t=0.04,0.08,\ldots,0.32$.

The primary error is

$$E=\left[\frac{\sum_{t\in\mathcal T}\sum_{i=0}^{31}(U_i(t)-\bar U_i^{\mathrm{ref}}(t))^2}
{\sum_{t\in\mathcal T}\sum_{i=0}^{31}(\bar U_i^{\mathrm{ref}}(t))^2}\right]^{1/2}.$$

The initial time is excluded because its error is zero by construction. This is a relative norm aggregated over space and the eight noninitial observation times, not the mean of eight relative errors. Using a common time grid prevents a method with more internal steps from being weighted differently. The observation grid is finite; transient errors between observations can be missed, although breakdown checks run at every internal step.

A candidate qualifies only if **all four** validation rollouts finish and meet the target. Among qualifying candidates, we freeze the one with the smallest median measured validation runtime. If none qualifies, record “no validation schedule”; do not relax the target after looking at test results. Candidate selection uses one runtime measurement per validation trajectory, so small timing differences may affect a choice. The final primary schedule timings are repeated more carefully.

Model checkpoints, normalization, accuracy targets and schedules are now fixed. The full test sweep is diagnostic; it is not used to retune them.

---

## 9. Run all test comparisons, retaining failures

The proposal's six main configurations use `none` or `native` learning. The three `shared` configurations are controls. With 12 test trajectories and seven step sizes this makes 756 runs. Numerical breakdowns and nonlinear-solve failures stay in the table; they are assigned infinite error for target qualification.

The conservation column reports the largest absolute change in $h\sum_iU_i$ across stored states. It can remain small even when a conservative method produces a very inaccurate solution.

---

### 9.1 Accuracy and allowable steps

Solid curves use solver-adapted learning; dashed curves omit learning. Curves show median test error over four profiles at each viscosity. A cross at the top indicates that at least one profile failed at that step. Thus a low median by itself is not a successful result.

For the unlearned explicit baseline, the familiar scales are

$$\Delta t_{\mathrm{adv}}=\frac h a,\qquad
\Delta t_{\mathrm{diff}}=\frac{h^2}{2\nu}.$$

They must also be considered together. A sufficient forward-Euler monotonicity bound for this baseline, while $|U|\leq a$, is

$$\Delta t\left(\frac a h+\frac{2\nu}{h^2}\right)\leq1.$$

We call a group clearly **diffusion-limited** when $\Delta t_{\mathrm{adv}}/\Delta t_{\mathrm{diff}}>2$. This diagnoses a numerical restriction; it does not mean diffusion dominates every physical scale. The vertical dotted line shows the diffusion-only limit, not an exact learned stability threshold. Learned fluxes can have different derivatives and therefore different restrictions.

---

**Recorded result.** The ratio of the advection-only bound to the diffusion-only bound is **0.256, 1.024 and 6.144** for viscosities 0.005, 0.02 and 0.12. Only the last group satisfies our declared “clearly diffusion-limited” criterion.

At the smallest tested step, ordinary semi-implicit integration has median errors **22.25%, 16.27% and 9.04%**. Decreasing the step does not remove this coarse spatial error. The shared learned flux reduces these to **0.617%, 0.237% and 0.179%**, respectively. Thus the spatial benefit of learning survives using semi-implicit time integration in this pilot.

The primary six-method sweep contains **34 breakdowns in 504 runs**, all in explicit configurations at overly large steps. The shared-model controls add 16 breakdowns in 252 runs. All these failures remain in the tables. None of the tested implicit or semi-implicit configurations suffered a numerical breakdown, but several complete runs still miss the accuracy target.

Some error curves are not monotone as the step decreases. Spatial numerical dissipation and time error can partly cancel. Therefore a good result at one step is not enough to claim a uniformly better spatial operator or a general convergence rate.

---

### 9.2 The central test: runtime at the frozen accuracy target

Use each method's validation-selected schedule on the same four test profiles per viscosity. The table reports median and worst error, the number meeting the target, and runtime. Only a row with **4/4 passes** qualifies for a cost comparison at that target. A method with no qualifying schedule is not credited with a speedup.

For the primary 10% target, each trajectory has one warm-up followed by five timed repetitions; we take the median of those repetitions and then the median over four profiles. Tensor creation, time steps, network evaluations, FFT solves, Newton iterations and residual checks are included. Reference generation, training, plotting, error evaluation and file export are outside the simulation timer. Each timed run is a complete rollout; no intermediate reference state is supplied. The code runs on one CPU thread in float64, with no GPU, batching across test profiles or compiler optimization.

These measurements compare **these implementations at 32 cells**. Dense Newton and small-tensor overhead can matter greatly. They do not establish production-scale speedups. The 5%/20% sensitivity tables are retained in the exported results; those secondary timings use a single rollout.

---

| Configuration at viscosity 0.12 | Frozen step | Median error | Worst error | Median runtime | Target passes |
|---|---:|---:|---:|---:|---:|
| Explicit, no learning | 0.000625 | 9.24% | 9.57% | 15.950 ms | 4/4 |
| Explicit, adapted learning | 0.0025 | 0.61% | 0.93% | 9.709 ms | 4/4 |
| Semi-implicit, no learning | 0.04 | 4.65% | 5.51% | 0.342 ms | 4/4 |
| Semi-implicit, adapted learning | 0.02 | 2.74% | 5.38% | 1.482 ms | 4/4 |
| Implicit, no learning | 0.02 | 6.40% | 7.27% | 5.808 ms | 4/4 |
| Implicit, adapted learning | 0.02 | 3.12% | 6.05% | 13.836 ms | 4/4 |

**What this answers.** Learned semi-implicit integration uses an **8-times larger step** than learned explicit integration, and runs **6.55 times faster** at the common 10% requirement in the diffusion-limited group. Both satisfy the target on all four test profiles.

However, ordinary semi-implicit integration also meets that target and is **4.33 times faster than learned semi-implicit integration**. The proposal's stronger hope—an additional runtime saving beyond implicit diffusion alone—is therefore **not supported at the primary 10% target** in this group. Learned semi-implicit integration has lower median error, but a 10% requirement does not reward accuracy beyond that threshold.

At viscosities 0.005 and 0.02, none of the three unlearned Rusanov methods has a qualifying validation schedule at 10% on this grid. That means “no qualifying configuration among those tested,” not infinite cost for every possible classical method.

**Accuracy-target sensitivity.** At the stricter 5% target, all nine solver-adapted solver/viscosity combinations pass on all four test profiles, while none of the nine unlearned Rusanov combinations has a qualifying validation schedule. For viscosity 0.12, learned semi-implicit integration selects $\Delta t=0.01$ and has median/worst errors **1.15% / 2.35%**. This establishes a useful accuracy capability on the fixed coarse grid. It does not yet establish a cost advantage over a refined or higher-order classical solver. Secondary-target timings were not repeated five times.

---

### 9.3 Shared-network control: did solver adaptation change the conclusion?

Now include the model trained only on spatial flux labels. Since its weights are identical across all three solvers, differences between those rows arise from the time integrators and their frozen steps. Compare `shared` with `native` within a solver to see the effect of adaptation. Each row still has its own validation-selected step at the same fixed error target.

Interpretation rule: improvement with the shared model supports retention of a **spatial** learning benefit. Improvement only after native adaptation supports the effectiveness of that solver-network pair, but may include compensation of time-discretization error. The two statements are not interchangeable.

---

**Recorded result.** At viscosity 0.12 and $Delta t=0.000625$, the shared model gives median errors of **0.192% (explicit), 0.179% (semi-implicit), and 0.187% (implicit)**. The same spatial model therefore remains effective with all three time integrators; the improvement is not dependent on training it through just one of them.

Native adaptation can improve operation at larger steps. For example, the shared and native semi-implicit models both select $Delta t=0.02$ at the 10% target, with median errors **3.96%** and **2.74%**, respectively. However, at the smallest step the native semi-implicit model has **1.44%** median error instead of the shared model's **0.179%**. Its short-window training has partly adapted to finite-step behavior. It should not be described as an unqualified improvement to a time-independent spatial flux.

For presenting the project, use the shared model to discuss **spatial benefit retained across integrators**, and the native models to discuss **performance after fair solver-specific adaptation**.

---

## 10. A separate stability diagnostic

Smooth initial data may not immediately excite the fastest unstable grid mode. Completing eight large steps therefore does not prove a method is stable. We use two additional checks, separate from the primary unperturbed accuracy comparison.

First linearize around the constant state $U=0$. For $S'=A'+C_\theta'$ and diffusion matrix $D$, perturbations obey

$$G_{\mathrm{FE}}=I+\Delta t(S'+D),$$
$$G_{\mathrm{IMEX}}=(I-\Delta tD)^{-1}(I+\Delta tS'),$$
$$G_{\mathrm{BE}}=[I-\Delta t(S'+D)]^{-1}.$$

The largest magnitude of the eigenvalues is the asymptotic linear amplification factor. We project out the constant mode because mass conservation gives that mode an amplification of one. A remaining factor above one indicates growth near this constant state. A factor below one is only a local linear test; it is not a nonlinear stability proof for arbitrary states. Plot values above four are clipped by the axis limit.

Second, add a mean-zero alternating perturbation $10^{-8}(-1)^i$ to one fixed test profile per viscosity and repeat the largest and third-largest steps. All methods get the same perturbation. The reference remains unperturbed; this diagnostic's deliberately tiny initial mismatch is far below our 5–20% targets. We report it separately rather than changing the main test initial conditions.

---

**Recorded result.** At viscosity 0.12 and $Delta t=0.04$, the mean-zero amplification factors are about **21.86 / 19.64** for ordinary/learned explicit integration, but **0.815 / 0.837** for ordinary/learned semi-implicit integration. The small-perturbation test also breaks down for both explicit versions at 0.04 and 0.01, while both semi-implicit versions complete.

The learned semi-implicit **accuracy-qualified** step at the primary target is 0.02. The standard diffusion-only explicit limit is $h^2/(2\nu)=0.004069$, so the selected learned step is about **4.92 times larger**. This provides evidence that the implicit-diffusion step advantage is retained here. It is an observed capability on these cases, not a theorem that the learned correction leaves the stability region unchanged.

At viscosity 0.005, even the unlearned explicit method can complete the short horizon at a step that has an unstable constant-state linear mode. This illustrates why “the run completed” is weaker than “the method is stable.”

---

## 11. Could an ordinary better spatial scheme explain the benefit?

Rusanov with piecewise-constant states is a deliberately simple common baseline. Beating it does not show that a neural network is the best way to improve the coarse spatial approximation. We therefore add an untrained **MUSCL + semi-implicit** control.

For each cell, form a limited slope

$$s_i=\operatorname{minmod}(U_i-U_{i-1},U_{i+1}-U_i),$$

where minmod returns zero when its arguments have opposite signs and otherwise keeps the smaller magnitude with their common sign. Reconstruct the left and right states at the interface:

$$U_{i+1/2}^{L}=U_i+s_i/2,\qquad U_{i+1/2}^{R}=U_{i+1}-s_{i+1}/2.$$

Use these in the same Rusanov flux, retaining the same centered implicit diffusion and IMEX Euler time step. This improves spatial transport in smooth regions without any training. The method is limited near extrema and discontinuities, so it is not globally second-order there. It uses the same validation selection and 10% target, then five repeated timings on the same test profiles. This is an additional control, not a replacement for the proposal's six methods.

---

**Recorded result.** At viscosity 0.12, MUSCL + semi-implicit selects $\Delta t=0.02$, passes **4/4** tests, and has median error **3.39%** at **1.039 ms**. It is faster than the learned semi-implicit method's **1.482 ms** at the same 10% requirement. At viscosity 0.02 it also passes 4/4, with median error **2.54%** and runtime **0.530 ms**. No MUSCL schedule qualifies at viscosity 0.005 on the searched 32-cell setup.

This strengthens the negative runtime finding: learning beats the simple Rusanov spatial baseline in accuracy, but a standard untrained reconstruction already provides a competitive improvement in two groups. We have tested MUSCL at 10% only; its performance at 5% and on refined grids is the next comparison to run.

---

## 12. One actual unseen numerical example

Use profile seed 200 at $\nu=0.12$, fixed before plotting because it belongs to the diffusion-limited group. Every displayed method uses its validation-selected 10% schedule. Rows with no qualifying schedule cannot be plotted at that target. The final profile alone can look good after strong diffusion, so the right panel shows the absolute spatial RMSE throughout the trajectory. The reported pass/fail decision still uses the complete relative space-time norm, not this single example.

---

## 13. Training cost and repeated-use cost

Training can be worthwhile only if later savings repay it. If a learned method saves $\delta t>0$ seconds per simulation and requires extra preparation time $T_{\mathrm{train}}$, the approximate break-even count is

$$M_{\mathrm{break\ even}}=\left\lceil\frac{T_{\mathrm{train}}}{\delta t}\right\rceil.$$

The table conservatively charges shared pretraining plus semi-implicit adaptation to the learned semi-implicit method, and treats the competitor as already available. It excludes reference-generation and hyperparameter-search costs, so a full project break-even count could be larger. Against learned explicit integration this is a conservative accounting convention, not a full difference of the two training pipelines. If either method fails the target, or there is no positive measured runtime saving, no break-even count is claimed.

Reference generation, reference audits, shared training, each adaptation and evaluation are reported separately. The validation runtime includes all three learning choices, and is not the cost of just one deployable model. The CSVs written below preserve the full 5%, 10% and 20% tables. The network checkpoint includes all four models and training-only normalization statistics.

---

## Sources and limits of the experiment

- **Project question and requested six-way comparison:** the attached *Learned Spatial Corrections with Semi-Implicit Time Stepping* proposal. Numerical choices and results in this notebook are new; the proposal itself claimed no results.
- **Finite-volume learned spatial discretization:** [Bar-Sinai et al., 2019](https://arxiv.org/abs/1808.04930). This motivates local learned spatial information; our small MLP and training policy are our own pilot choices.
- **Reference time integration and stable coefficient evaluation:** [Kassam and Trefethen, 2005](https://people.maths.ox.ac.uk/trefethen/fourth-order.pdf).
- **Implicit–explicit time integration:** [Ascher, Ruuth and Spiteri, 1997](https://doi.org/10.1016/S0168-9274(97)00056-1). Our coarse experiment uses first-order IMEX Euler, not their higher-order Runge–Kutta schemes.
- **Learning through numerical rollouts:** [Um et al., Solver-in-the-Loop, 2020](https://proceedings.neurips.cc/paper/2020/file/43e4e6a6f341e00671e123714de019a8-Paper.pdf). The present short-window adaptation does not reproduce their full training study.

The conclusions are limited by four test profile shapes, one training seed, one coarse resolution, three seen viscosities, a short time horizon, first-order coarse integrators, one architecture and one adaptation budget. Viscosity values are shared across splits: this tests generalization to new initial profiles, **not unseen viscosities**. There is no large-grid scaling study or claim of optimal tuning. Reference refinement and derivative checks reduce implementation uncertainty; they do not replace larger independent experiments.

---

## 14. What the experiment supports, and what to do next

**The learning benefit and the large-step benefit both survive, but they do not automatically combine into the cheapest method.** The shared model improves the spatial approximation with all three time integrators. Solver-adapted semi-implicit integration runs **6.55 times faster** than solver-adapted explicit integration in the diffusion-limited group at the 10% requirement. Yet ordinary semi-implicit integration is **4.33 times faster** than the learned semi-implicit method there, and the MUSCL control is also cheaper than learning at that target.

At 5%, adapted learning supplies accuracy that the tested unlearned Rusanov configurations cannot reach on the fixed grid. This is the promising direction to investigate next. The current result supports an **accuracy advantage on this coarse grid**, with a cost advantage over learned explicit integration; it does not support a general cost advantage over classical methods.

The recorded shared pretraining cost is **12.77 s**, plus **0.24 s** for semi-implicit adaptation including its validation checks. Against learned explicit integration at viscosity 0.12, the conservative training-only amortization estimate is roughly **1,582 trajectories**. There is no amortization against ordinary semi-implicit integration at the primary target because the learned rollout is slower. Reference-generation cost and broader tuning would increase preparation cost.

### The next experiment, in priority order

1. **Complete the 5% cost–accuracy comparison against classical alternatives.** Run MUSCL and ordinary solvers on 32, 64 and 128 cells, with time-step refinement. Average every candidate and reference onto the same 32 comparison cells before scoring. Select grid and time step on validation only. This determines whether learning saves work at an accuracy that classical spatial refinement can also achieve.
2. **Separate spatial learning from time-error compensation.** Keep the shared flux model as the spatial control. For native models, test a longer rollout-training window and a stronger flux anchor, or explicitly condition on the time step. Check accuracy as the step is reduced; do not accept a short-window gain that silently creates a larger small-step error floor. A model conditioned on step size would be a new architecture requiring a fresh controlled comparison.
3. **Check repeatability before a larger PDE project.** Use at least three training seeds, more held-out profile shapes, a longer horizon and unseen viscosity values. Keep an untouched final test set. Then profile network evaluation and the linear/nonlinear solves separately, and compare total cost for repeated simulations.

The immediate next run should be **the stricter 5% comparison with MUSCL and refined classical grids**. Proceed to a Navier–Stokes extension only if a useful advantage remains after that comparison; otherwise the result of this project is a clear boundary on when learning is worth its cost.
