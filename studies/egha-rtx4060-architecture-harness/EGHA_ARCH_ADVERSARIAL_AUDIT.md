# Adversarial architecture audit

## E1. What is actually balanced

For a prescribed squared gradient norm at each update, plain gradient descent

accumulates a sum of squared step lengths equal to the sum of rate

squared times that norm. Cross terms would enter the squared displacement

from initialization. For a head normalized to unit gradient

norm, the first quantity reduces to a sum of squared rates. If full mass

is positive and tail mass is zero no finite rate works. Otherwise a

positive multiplier is unique when both masses are positive. Its square

is their ratio, which need not have a rational square root.

| Sampling rule | Full sum of squared factors | Tail sum | Multiplier | Energy at peak 1/512 |
|---|---:|---:|---:|---:|
| Linear, 13 updates, birth index 7 | 63/13 | 7/13 | 3 | 63/3407872 |
| Three cosine phases, dwell 144, 80, 48, birth index 224 | 192 | 3 | 8 | 3/4096 |

The continuous integral of the squared linear schedule gives a full-to-tail

ratio of 2197/216, versus 9 for the grid. The four-step linear grid cut at

two requires a square of 6, ruling out a rational multiplier. The cosine

example holds rational samples at three phases. It makes no rationality

claim for an arbitrary uniform cosine grid. Shifting the cut, clipping

the rates to the old peak, using the squared multiplier as the rate,

or matching first moments fails these controls.

The pre-birth quadratic has curvature 33/20. After the specified melt it

is 1. For old and new rates u and v with unit curvatures and a half-gain

teacher, set c = u(2-u). The joint strict ceiling at 0 < u < 2 is

0 < v < 2c/(c+1/4). I rebuilt the two leading minors from the update

columns and tested every active pair, equality and a rational overshoot.

The zero endpoint is a hold. Stable diagonals alone fail at u = 1/2048

and v = 1/128. Two shears of 1/2 sharing a single old coordinate fail

jointly at diagonals 3/4 and 1/2 even though each passes alone.

The ceiling concerns the specified surrogate. It cannot certify the

optimizer trajectory, equal task progress or convergence of the full network.

With the identity frame the old regularizer changes from unit stiffness

to 7/20 at the common reanchor. Unit directions can move any single

new coordinate by at most 48/256 across the cosine tail. Even adding

the initial 1/8 gives only 5/16, strictly inside the 3/8 gain guard.

## Isolation and wake-up

Zero in the old-output, new-input block keeps the projected recurrence

unchanged tick by tick for matched initial states and controls. The public

readout must also stay closed. A new-to-old edge can escape detection on

the first tick when the new state is initially zero. My negative control

catches it on the second tick. A readout leak is visible immediately.

Exact equality of logits gives zero public loss shock for any identical

loss and target. The auxiliary objective changes at birth.

An active incoming weight alone gives **zero** public task gradient when

the output is closed. The private classification term has zero incoming

gradient at a zero new readout as well. At the old anchor, the summed

half-square auxiliary gives derivative 1/8 - 1/4 = -1/8 on each incoming

coordinate. Exact symmetric differences recover this coefficient because

the polynomial is quadratic. A detached learner or initialization at the

target gives zero. A live teacher would add 1/16 to its old coordinate.

A positive finite normalization preserves the nonzero direction. This

is an auxiliary wake-up on the first private backward pass, with no claim about

a nonzero task gradient through a closed latch.

## Depth, observer and memory

I summed the forward and adjoint Stein series independently. For diagonal

entries a = 33/64 and d = 1/2 the lower entry at power j is

24(a^j - d^j). Summing its products with the diagonal terms gives

geometric series with ratios q a^2, q d^2 and q ad. Both discounted

matrix caps pass at q in {1/4, 1/2, 63/64}. At radius 15/16 the defect

has first minor 1935/4096 and determinant 274671/1048576. This checks a

homogeneous settling map with a fixed drive. The rational rotation test

also checks projection over six dwell lengths. The observer solves the

ridge normal equations with diagonal regularization 2 for the shear

medium. Inexact arithmetic, learned estimates and closed-loop feedback

need their own validation.

The independent bit codec builds even-weight basis words and identifies

a substitution by re-encoding the received payload. All 640 singles

repair and 204480 distinct doubles veto. Linearity permits one base word

for the pair scan. Bits 0, 1 and 10 together furnish a false correction.

The trusted single-owner store requires canonical pages, reliable local

logic, addressing and undo storage. Each rollback returns the previous

page image and clears the full 160-bit register. The test exhausts 625

four-write histories with aliases, boundary fields, legitimate zero

records and staged failure. Dirty initial scratch and FIFO reversal both

break semantics. The packed representation admits unrestricted row

bits. The public graph API also constrains successors to allocated keys.

The recall guarantee is conditional on authorized commands and accepted

transfers. Rejection withholds the answer. A collision at a cut loses

some deterministic answer, and a randomized decoder on a fiber of size

m has worst success at most 1/m. Memory accounting alone implies no

error rate for an arbitrary attention system.

## E2. Capacity checks

The embedding contributes 65536 parameters, twelve blocks 52224 and

each gain plus readout 4352. Counts are 122112 before birth and 126464

after. Four FP32 arrays for parameters, gradients and both Adam moments

cost 2023424 bytes at the larger count, inside 128 MiB. The plan also

assigns 2048 MiB to activations and backward, 256 to logits and losses,

128 to staging, 512 to workspace and 1536 to runtime overhead. I added

four graph images with 80 bytes per four rows rounded up, 512 records

of 20 bytes and a four-byte depth each. Total protected storage grows

linearly. Fixed parameter count and bounded live state require streaming

and bounded training unroll.

I checked every integral L from 8192 through 262144, including partial

pages. The largest hybrid plan is 4852850704 bytes, leaving 2126471152

bytes below 13/2 GiB. The dense comparator spends 49152 bytes per

position for full K and V at batch four with twelve layers, width 256

and two-byte elements. Cache alone first exceeds 8 GiB at 174763.

Adding 19013632 bytes of dense weights moves that crossing to 174376.

Omitting V would wrongly admit the largest case. A smaller KV width,

offload, quantization or a different retention policy changes the result.

These are planned allocation pools and a specified dense lower bound.

**NO_FORCED_LINK** applies to measured peak allocation, training curves,

perplexity, speed, energy and hardware feasibility.

## Implementation review

I read the full model and training source, including the lazy class

factory, scheduler, graph transactions, host admission and telemetry.

This was a static tensor and differentiation review plus isolated

standard-library execution. It did not run a tensor backend.

| Stage | Shape or dependency checked |
|---|---|
| Episode | Four rows of 32 tokens, four by 32 by 256 features and noise, four by 16 integer targets. The second token carries the previous authorized reply. Held-out key ranges are disjoint. Scrambling preserves inputs and the multiset of targets. |
| Adapter | Two 256 by 8 factors form left 256 by 16 and right 16 by 256. The solve has 16 rows and 256 right-hand sides. Both row-action transposes are necessary. The solve stays differentiable and only its diagnostic runs outside gradient tracking. |
| State | Carry is four by 256. Stacking restores the time axis. Only the final block uses incoming gains. A fresh private lane receives the detached old tick before the old tick advances. |
| Observer | Splitting the last axis produces 128 pairs. Merging restores 256 channels. Both readouts return four by 32 by 16. Odd positions flatten to 64 by 16 against 64 targets. |
| Backward | Detached teacher, detached old logits and detached private drive separate the two backward passes. The new gain and synthesis matrix stay live. The saved anchor is a clone. No retained shared backward graph is needed. |
| Update | Trunk parameters alone enter AdamW and clipping. The gain splits into four groups of 64 and the readout into 16 by 4 by 64. Joint normalization reduces over classes and the last axis for each head. In-place steps occur after both backwards under disabled gradient tracking. Evaluation accumulators have no gradient history. |

For the low-rank correction, write the factors as L and R with LR skew.

Then L(I+RL)^(-1) = (I+LR)^(-1)L and the inverse on the right has

operator norm at most one. Twice the Frobenius norm of L times the

solve residual norm bounds the exact correction error when the products

are exact. A measured floating residual alone cannot enclose rounding

throughout the computation.

One FP32 event tensor across the full batch and unroll takes 131072

bytes. The activation pool holds 16384 such equivalents. A full

16-class logit tensor takes 8192 bytes. These cross-checks do not

bound an allocator high-water mark. The reference episode uses host

graph storage at 8192 slots per stream. E2 charges the packed graph

against the device budget even if it is kept on the host.

With third-party imports blocked I checked the missing dependency

exception, the disabled host admission path, and matched episodes at

steps 0, 144, 224 and 271. Realized per-head energy, exact replay of

the old floating logit trace, measured resource use and performance

gates still require a future guarded run.

The stream wraps a pure transition. It passes the previous reply into

the prediction and updates the clock, carry and prior only after the

acceptance decision. Late veto or a thrown transition reverses a staged

write. I exercised 729 rejections covering all key and successor pairs in

a nine-slot table at three payloads, with late veto, transition failure

and double substitution. They preserved both graph buffers, depth,

clock, prior and carry. The checkpoint constructor registers the

anchor and any saved new bank before strict loading. The initial device predicate would also

admit a higher-memory variant. The revised code checks the exact product

name and total memory in 7680 to 8192 MiB, and samples both free memory

and competing compute processes. I verified the rejection controls

without probing hardware.

An extra scheduler sweep used all 81 four-sample grids over {0, 1/2, 1},

every cut and three old power profiles (unit, increasing squares and

reversed squares) against unit new powers. All 972 decisions agreed

with the independent root and strict cap tests.

## Disposition

The code review found no remaining shape, gradient isolation,

in-place mutation or optional import blocker for the stated experiment.

The original broad hardware admission test has been narrowed. The

primary clipping control now exercises both schedules. The evidence

supports the conditional mathematics and the CPU tests. No accelerator

measurement is implied.

## Reproduction record

The independent script imports only the standard library. It checks

optional prose fingerprints and never loads a peer program. The primary

verifier needs its adjacent model source. I ran each entry with

`-I -B`, `-I -O -B` and `-I -B -W error` in place and in clean temporary

directories without the reference tree. Per entry, stdout matched byte

for byte across all six executions, exit status was zero, stderr was

0 B and PYCACHE=0. The hashes below cover stdout including its final

newline. The release manifest separately covers file contents.

| Entry | Bytes | SHA-256 of stdout |
|---|---:|---|
| `verify_egha_model_arch.py` | 399 | `701828158fac0e6144a9e814b8db96afb1e406e525d6f0d6fe56801e3290a8f8` |
| `verify_egha_model_arch_independent.py` | 573 | `6473da88b7d32aaf918b408e0339ff082060fbabb120904f91344c6662751e5d` |
| `egha_hybrid_model.py --mode cpu-verify` | 205 | `b82b0aef0f18d0b390ae96465e9ad37510e81cefa214e31db9ec7e36f8dcb773` |
