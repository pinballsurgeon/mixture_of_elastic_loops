# mixture of elastic loops

## fixed-depth recurrent routing, learning, and compute-memory tradeoffs

technical report · artifact version 0.1 · 14 december 2026

### abstract

mixture of elastic loops (moel) combines a transformer token front end with a synchronous bank of residual mlp branches. the released 3,284-parameter model reaches test nmse of 0.08434 at standard scale and 0.12030 at 1.5× state scale after 8,000 updates on one synthetic ordered-composition task. this report derives the arithmetic and storage requirements, measures cpu latency and autograd save volume, and tests how a trained checkpoint responds to changes in recurrence, messaging, and output gates. a separate paired retraining screen examines whether short-budget results track those frozen-checkpoint interventions. physical energy measurements are reserved for an instrumented experiment.

### 1. relation to mixture-of-loops transformer

zhu et al. use a recurrent transformer stack whose attention can read key-value memory across depths and passes. in their restart architecture, strict-prefix feedback removes a same-position dependency and permits single-traversal autoregressive decoding under the paper's conditions. the corresponding research question here is narrower: what changes when repeated computation occurs over a bank of routed hidden vectors downstream of a transformer encoder? moel makes one attention pass per example, carries branch states across synchronous rounds, and reads one regression output. its token attention and branch router operate over different axes. the paper's language benchmarks and decoding timings are external context. [zhu et al., arxiv:2611.34923](https://arxiv.org/abs/2611.34923)

### 2. model and recurrence

let $T$ be tokens, $f$ input features per token, $d$ attention width, $q$ feed-forward width, $s=Tf$, $L$ branches, $w_i$ the hidden width of branch $i$, $R$ rounds, and $o$ outputs. the pre-normalized transformer uses learned token positions, multihead self-attention, a gelu feed-forward sublayer, and a residual token projection to obtain $x$ in $\mathbb{R}^s$. let $A(x)$ be a row-softmax router, and $g(x)$ an output softmax mixed with a uniform prior of mass $\rho$:

$$
A_{ij}(x)=\operatorname{softmax}_j(a_{ij}(x)),\qquad
g_i(x)=(1-\rho)\operatorname{softmax}_i(b_i(x))+\rho/L.
$$

every branch starts at the same encoded state. the row index of $A$ identifies a recipient and the column identifies a sender. the diagonal is allowed. for a fixed input, both $A$ and $g$ remain constant while the loop states evolve:

$$
h_i^0=\tanh(W_e x+b_e),\quad
z_i^r=h_i^r+\alpha\sum_j A_{ij}h_j^r,\quad
h_i^{r+1}=h_i^r+\beta D_i\tanh(U_i z_i^r+u_i)+\beta d_i.
$$

the output is $\hat y=b_o+\sum_i g_i W_o h_i^R$. the film reports the norm of each term $g_i W_o h_i^R$, normalized by the sum of norms. cancellation between terms can lower the magnitude of their sum, so output shares describe the decomposition of the current prediction. they do not quantify the accuracy lost when a term is removed.

**local dynamics.** at fixed $x$, the state-to-state jacobian is $J_r=I+\beta B_r(I+\alpha A\otimes I_s)$, where the diagonal blocks of $B_r$ are $D_i\,\mathrm{diag}(1-\tanh^2(U_i z_i^r+u_i))\,U_i$. a branch's nonlinear increment has jacobian rank at most $\min(s,w_i)$, though the residual jacobian can have full rank. with the block maximum norm induced by a consistent within-state norm, $\|A\otimes I_s\|=1$ and $\|J_r\|\leq 1+\beta(1+\alpha)\max_i\|D_i\|\|U_i\|$. the product of these jacobians describes perturbation propagation across rounds. the bound allows amplification and provides no contraction guarantee. derivatives with respect to input also involve the encoder, router, and gates.

### 3. arithmetic and memory accounting

the forward count includes dense linear maps, attention score and value products, message products, and the gate-weighted sum. one multiply–accumulate is one counted mac. bias additions, normalizations, exponentials, activations, masks, and elementwise residual operations lie outside this count.

$$
\begin{aligned}
M_{\text{front}} &= T(2fd+4d^2+2dq)+2T^2d,\\
M_{\text{fixed}} &= M_{\text{front}}+s(s+L^2+2L+o),\\
M_{\text{round}} &= L^2s+2s\sum_i w_i,\\
M_R &= M_{\text{fixed}}+R M_{\text{round}}.
\end{aligned}
$$

the parameter count includes biases, positional embeddings, both layer norms, and the shared readout:

$$
P=Td+(f+1)d+4(d+1)d+4d+(d+1)q+(q+1)d+(d+1)f
 +(s+1)(s+L^2+L+o)+\sum_i[(s+1)w_i+(w_i+1)s].
$$

for the release, $M_{\text{fixed}}=4{,}380$, $M_{\text{round}}=1{,}452$, and $P=3{,}284$. one, three, and six rounds thus require 5,832, 8,736, and 13,092 macs per example. float32 parameter payload is 13,136 bytes for all three. two standard float32 adam moment tensors add 26,272 bytes. with model weights and gradients, those four parameter-sized arrays total 52,544 bytes. metadata, workspace, and saved activations are separate.

the dense attention score matrix has $H T^2$ entries per example for $H$ heads. a single loop-state snapshot has $Ls$ entries and the router has $L^2$. inference can stream successive loop states. exporting every round retains $RLs$ entries. the full trace contains $HT^2+L^2+L+RLs+(L+1)o$ scalars. this is a logical tensor payload. serialized json and python object sizes differ.

an idealized compulsory-traffic calculation can use $Q_{\min}=4[P+B(s+o)]$ bytes for batch size $B$ when each parameter is read once at the nominated boundary and only inputs and outputs otherwise cross it. at three rounds, taking two floating-point operations per mac gives $2BM_R/Q_{\min}$ of roughly 1.32 flop/byte at batch 1 and 35.62 at batch 32. reselection of the memory boundary, cached weights, materialized intermediates, and kernel overhead change observed traffic. a roofline comparison requires measured or justified traffic $Q$ and platform ceilings. the estimated intensity alone cannot classify this implementation as bandwidth-bound. [williams et al., 2009](https://doi.org/10.1145/1498765.1498785)

### 4. measurement protocol and systems results

the release checkpoint is profiled on one windows amd64 host with python 3.13.6 and pytorch 2.15.0 cpu at one torch thread. the input tensors and python lists are prepared before timing. each cell uses eight warmups and 31 timed invocations. raw call times, medians, and 95th percentiles are in the artifact. the python memory register is a separate tracemalloc observation for a warmed call. it covers traced python allocations during the call. it excludes resident model objects and native torch allocations.

| rounds | macs/example | pytorch ms, batch 1 | pytorch ms, batch 32 | python ms, batch 32 | autograd save payload bytes, batch 32 |
|---:|---:|---:|---:|---:|---:|
| 1 | 5,832 | 0.691 | 0.802 | 30.544 | 120,192 |
| 3 | 8,736 | 1.010 | 1.249 | 43.999 | 180,352 |
| 6 | 13,092 | 1.744 | 1.876 | 64.365 | 270,592 |

the autograd column sums element payloads across saved-tensor hook events in a single forward/backward. one object or shared storage can contribute more than once. this metric quantifies the save volume and is not peak resident memory. for these conditions the additional save payload is 30,080 bytes for each extra round at batch 32. the measured scaling supports separate accounting for parameter reuse and training activation cost. elapsed time remains specific to this host, backend, and runtime configuration.

![cpu latency and autograd save volume](figures/resources.png)

### 5. learning and fixed-checkpoint interventions

the ordered synthetic task mixes two compositions of nonlinear teacher operators, with context adjusting the blend and intermediate scales. normalized mean squared error is the mean squared residual divided by the mean squared target. the public curriculum exposes zero through four context signals, varies the final-phase training state scale from 0.7 to 1.3, and selects a checkpoint by validation nmse within the final phase.

the released checkpoint was evaluated again on 4,096 paired inputs per scale, with the same underlying state and context samples reused across the scale sweep. the teacher is unchanged and the sample seed is new. in the frozen-checkpoint interventions, weights remain fixed and only the named execution setting changes:

| inference condition | nmse, 1.0× | nmse, 1.5× |
|---|---:|---:|
| trained three rounds | 0.08613 | 0.12304 |
| one round | 0.64427 | 0.60599 |
| six rounds | 1.58183 | 1.40615 |
| message amplitude zero | 0.14991 | 0.17813 |
| uniform output gates | 0.70185 | 0.69263 |

the original three rounds were best at all four tested scales. extending the loop horizon at fixed weights sharply worsened performance here. forcing uniform gates changed the output substantially, and removing message amplitude also increased error. these are within-checkpoint dependencies, so their interpretation differs from that of a separately trained control. zeroing a scale in this implementation leaves the underlying dense operation in place.

![validation trajectory and scale interventions](figures/learning.png)

### 6. paired retraining at a short budget

four variants were trained from scratch on each of five teacher and initialization seeds (42107–42111). within a seed they share parameter shapes, initialization, data stream, optimizer rates, and 200 updates (five phases, five epochs per phase, eight updates per epoch, batch size 128). checkpoint selection used an independent validation stream restricted to the final phase. standard- and scaled-test streams were evaluated after selection. this is an update-matched screen. the one-round model uses fewer forward macs per update, while suppressing messages or fixing the gates leaves the executed dense products in place.

| training condition | mean standard nmse | mean 1.5× nmse | standard paired difference vs. three rounds |
|---|---:|---:|---:|
| three rounds | 0.59038 | 0.60373 | — |
| one round | 0.60461 | 0.61858 | +0.01422 |
| message amplitude zero | 0.59434 | 0.60726 | +0.00395 |
| uniform output gates | 0.58988 | 0.60195 | −0.00051 |

all five standard-scale pairs favored three rounds over one round and favored the routed model over the message-free variant. two of five favored learned gates over uniform gates. the average standard difference for uniform gates is small and changes sign across seeds. the large fixed-checkpoint penalty from forcing uniform gates did not reproduce as a short-budget learning advantage for learned gates. the two experiments ask different questions and use different training budgets. the screen gives descriptive paired evidence over five teachers. it does not establish a long-budget, compute-matched, or cross-task advantage.

![per-teacher paired deviations from three rounds](figures/paired.png)

### 7. energy and follow-up

the report includes an instrumented power-collection protocol and an integration script. energy comparisons require completed work counts, gross and idle-adjusted joules, measurement boundaries, and repeated trials. future comparisons should pair independent teachers and initializations and distinguish fixed parameter, fixed mac, and fixed wall-clock budgets. a training-efficiency claim requires a predeclared quality target and reporting of runs that exhaust their budget. [energy protocol](energy-protocol.md)

the broader workspace contains separate private-view, packed-execution, compositional, and continual-learning experiments. those systems use different code, teachers, controls, and compute accounting. they are candidates for companion records with their own source snapshots and evidence. the present artifact is a study of the release-linked transformer-backed vector regressor.
