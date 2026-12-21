# or-verify

**Disclaimer**: this exercise has a pure educational target and has been developed using both Anthropic LLMs 
and local LLMs (such as Kimi K3).

A small language model learns to write optimisation models, with a solver as the judge.

Turning a business problem stated in words into a correct mathematical model is the
expensive, expert part of operational research. Language models can draft such models
as code, and optimisation has an unusual advantage for training them: a solver can run
the code and an optimum can be checked, so correctness is verifiable automatically and
can serve as a reward. This repository builds that loop end to end on a single 32 GB
V100: classic models to learn the field (stage 0), an evaluator that runs untrusted
model-written programs in a sandbox and scores them against reference optima (stage 1),
and solver-filtered self-training of a 4B-parameter model (stage 2). It measures where
the verifier signal helps, where it does not, and why.

Every number below was measured in this repository and can be regenerated with the
commands under [Reproducing](#reproducing); each script in `scripts/` prints the table it
produced.

## Results

Qwen3-4B-Instruct-2507 before and after two rounds of solver-filtered self-training on
MAMO-EasyLP. Held-out benchmarks were evaluated once, after the checkpoint had been
chosen on a separate dev split. 8 samples per problem, temperature 0.7, correct if
`|pred − ref| / (|ref| + 1) < 1e-4`; 95% bootstrap intervals over problems; Δ is the
paired difference over the same problems.

| benchmark | problems | base pass@1 | self-trained pass@1 | Δ pass@1 | base pass@8 | self-trained pass@8 | Δ pass@8 |
|---|---|---|---|---|---|---|---|
| NL4OPT | 245 | 0.312 [0.274, 0.349] | 0.631 [0.574, 0.688] | **+0.319** [0.281, 0.357] | 0.665 | 0.718 | +0.053 [0.020, 0.086] |
| IndustryOR | 99 | 0.155 [0.107, 0.207] | 0.240 [0.169, 0.314] | **+0.085** [0.044, 0.130] | 0.374 | 0.384 | +0.010 [−0.030, 0.051] |
| MAMO-Complex | 210 | 0.129 [0.094, 0.165] | 0.160 [0.118, 0.204] | **+0.032** [0.010, 0.054] | 0.271 | 0.262 | −0.010 [−0.043, 0.024] |
| OptMATH | 128 | 0.045 [0.017, 0.080] | 0.036 [0.014, 0.065] | −0.009 [−0.020, 0.001] | 0.086 | 0.086 | 0.000 [−0.039, 0.039] |
| *dev (MAMO-Easy)* | 100 | 0.380 [0.324, 0.436] | 0.820 [0.746, 0.885] | +0.440 [0.383, 0.496] | 0.790 | 0.880 | +0.090 [0.030, 0.150] |

What the table says:

- **Self-training made the model reliable, not more capable.** pass@1 rose towards the
  base model's pass@8; pass@8 itself barely moved outside NL4OPT. Training only on the
  model's own verified successes cannot teach what it never gets right.
- **Transfer follows similarity to the training pool.** NL4OPT, made of short word
  problems with small LPs like the training pool, doubles. OptMATH, with large
  scheduling, routing and facility problems, does not move.
- **No GRPO**, by decision: after one round of self-training, 78% of training problems give
  all 8 samples the same reward, so a group-relative policy gradient would get zero signal
  from them (measured on the training-set samples of each self-training iteration).

## Follow-up: checking formulations on perturbed instances

Generated word problems from six families (production, transportation, integer covering
worded explicitly and implicitly on identical data, knapsack, fixed-charge production)
with optima from the tested stage-0 models. The model writes `solve(data)`, which runs on
the base instance and four perturbed ones (`eval/multi_instance.py`). 120 problems × 4
samples:

| model | base-instance pass@1 | robust pass@1 | coincidental share of base passes |
|---|---|---|---|
| base | 0.240 | 0.167 | 30.4% |
| self-trained | 0.260 | 0.179 | 31.2% |

- **Implicit integrality.** When the text says only "how many pills" (as NL4OPT does)
  instead of "pills cannot be split", over 90% of programs use continuous variables. A
  single-instance score would be 0.35–0.38; robust pass@1 is 0.00–0.01, and almost every
  pass is coincidental.
- **One Pyomo pitfall.** About 71% of programs re-assign a `Constraint` or `ConstraintList`
  to the same attribute inside a loop, which silently keeps only the last row. Repairing
  just that (`scripts/repair_loop_constraints.py`) would lift robust pass@1 on the other
  five families from 0.20 to 0.54 (base). It explains every coincidental pass outside
  the implicit family, in two independent problem draws.
- **Self-training does not reliably transfer here:** +0.013 [−0.031, 0.056] robust, and
  worse on knapsack. A first draw had shown a significant +0.048; it did not replicate.

Produced by `scripts/multi_instance_compare.sh`, `scripts/compare_multi_instance.py`
(paired differences, per family), `scripts/integrality_wording.py` and
`scripts/repair_loop_constraints.py`.

## Follow-up: infeasible instances, a prompt change, and a multi-instance training signal

The plans and decision rules were committed before any of these runs (messages of
commits `b93f576` and `a834047`).

**Infeasible instances.** A seventh family, `commitments` (product mix with minimum
delivery contracts), makes half of its perturbed instances infeasible: the contracts
exceed capacity, and the only correct answer is `"status": "infeasible"`. 60 problems ×
4 samples, multi-instance prompt without and with one sentence of advice ("check the
solver's termination status before reading any value"):

| model | advice | base-instance pass@1 | correct `infeasible` answers | exceptions inside `solve` |
|---|---|---|---|---|
| base | no | 0.058 | 0 | 28/28 |
| base | yes | 0.100 | 0 | 41/48 |
| self-trained | no | 0.046 | 0 | 18/22 |
| self-trained | yes | 0.021 | 0 | 9/10 |

The last two columns count the infeasible instances of samples whose base instance was
right (`scripts/infeasibility_handling.py`). The advice is not missing knowledge: 234 of
240 base programs and all self-trained ones test `termination_condition` even without
it. The test never runs, because `SolverFactory("appsi_highs").solve(m)` loads the
solution by default and raises when there is none. Correct handling needs
`solve(m, load_solutions=False)` before the check. Base-instance accuracy is low because
92–99% of these programs have the loop pitfall above.

Repairing both habits mechanically shows how close the models are
(`scripts/repair_infeasibility.py`). The solve-call repair passes `load_solutions=False`
and loads a solution only if one exists; nothing else in the program changes. Robust
samples out of 240, prompt without advice:

| repair | base | self-trained |
|---|---|---|
| none | 0 | 0 |
| solve call | 9 | 4 |
| loop constraints | 0 | 0 |
| both | 107 | 136 |

Neither repair alone is enough, and together they make 45–57% of all samples robust:
the models' formulations and status checks are mostly right, and two API habits hide it.

**Prompt v3** adds the same sentence to the benchmark prompt (`--prompt v3`; v2 remains the
default). Pre-registered rule: tested on MAMO-EasyLP dev, then run once on NL4OPT unless
significantly worse on dev. n = 8, paired over problems:

| run | v2 pass@1 | v3 pass@1 | v3 − v2 |
|---|---|---|---|
| MAMO-EasyLP dev, base | 0.380 | 0.420 | +0.040 [0.002, 0.079] |
| NL4OPT, base | 0.312 | 0.348 | +0.036 [0.014, 0.059] |
|   … 17 infeasible references | 1/136 | 2/136 | +0.007 [0.000, 0.022] |
|   … 228 feasible references | 610/1824 | 680/1824 | +0.038 [0.015, 0.062] |
| NL4OPT, self-trained | 0.631 | 0.611 | −0.020 [−0.032, −0.009] |

The sentence helps the base model, but not where it was aimed: the gain is on feasible
problems. With v3 the base model reports far fewer wrong statuses on problems that have
an optimum (100 → 6 `infeasible`/`unbounded` samples). This is consistent with its v2
programs defaulting to `"infeasible"` when anything is off. That is a reading of the outcome
counts, not a tested cause. The self-trained model was trained under v2 and loses
2 points with the new prompt, with more syntax errors (15 → 39) and `NameError`s
(3 → 40). pass@8 does not change significantly for either model. A prompt that names
`load_solutions=False` would be a new hypothesis, chosen after seeing these failures, and
is not tested here.

**Multi-instance verification as the training signal.** One LoRA fine-tune of the base
model per selection rule, on samples from a pool of the seven families (seed 1000, 700
problems × 8 samples). Evaluated on a fresh draw (seed 2000, 210 problems × 4 samples):

| training examples | count | base-instance pass@1 | robust pass@1 |
|---|---|---|---|
| none (base model) | | 0.233 | 0.150 |
| base instance right (robust + coincidental) | 944 | 0.480 | 0.257 |
| same rule, subsampled to 647 | 647 | 0.477 | 0.249 |
| right on every instance (robust) | 647 | 0.413 | 0.280 |

All three beat the base model on both metrics (paired CIs above 0). At equal size,
training only on robust samples gives +0.031 [0.007, 0.057] robust pass@1 and
−0.064 [−0.101, −0.031] base-instance pass@1. The robust gain is mostly implicit
integrality: on `pills_implicit`, robust pass@1 is 0.258 vs 0.033, because coincidental
passes there are exactly the continuous-variable programs, and training on them teaches
continuous variables. The base-instance loss is mostly `commitments` (0.217 vs 0.742),
where no sample is robust (none handles infeasibility), so the robust rule has no
examples of the family at all. Training and evaluation use the same families (different
draws), so this measures learning a distribution, not transfer.

Two checks, planned in commit `b6be111` before running:

- **A second training seed** (selection, subsample, initialisation and order all
  change) replicates the robust advantage of robust-only selection: +0.064
  [0.037, 0.093] (seed 0: +0.031). It again comes from `pills_implicit` (+0.275) and
  `production`. The base-instance cost shrinks to −0.020 [−0.050, 0.008], with
  `commitments` still −0.333.
- **Transfer to held-out benchmarks fails for the selection rule.** The prediction
  was that robust-only selection would beat the matched alternative on NL4OPT,
  because NL4OPT also leaves integrality implicit. It does not: −0.004 [−0.021, 0.014]
  (IndustryOR +0.009 [−0.016, 0.034]). Its programs do declare integers somewhat more
  often (39% vs 33% of NL4OPT programs that ran; `scripts/integer_declarations.py`), but
  that does not change the score overall. NL4OPT does reward integrality: relaxing the
  integer domains of correct programs changes the answer on 67 of the 116 problems where
  a correct integer program exists (`scripts/integrality_relaxation.py`, classified from
  the base, self-trained and third fine-tuned runs, not from the two compared ones). An
  exploratory split, chosen after the result, finds robust-only selection ahead on those
  67 (+0.041 [−0.002, 0.088]) and behind on the 49 where integrality does not matter
  (−0.054 [−0.102, −0.008]). The habit may transfer, and be cancelled by a loss elsewhere
  that is not explained (a rerun planned in advance, below, does not confirm it). All
  three fine-tunes improve on the base model
  by the same amount (NL4OPT +0.106 to +0.120; IndustryOR +0.024 to +0.044, significant
  only for the largest set). That points to the shared part, which is formatting and
  API habits learned from any verified sample, rather than the filter. Self-training on
  MAMO-EasyLP, whose problems are closer to NL4OPT, still does much better there
  (0.631 vs 0.428), though most of that gap is one crash (see "A crash that changes the
  NL4OPT comparisons" below).

Two more experiments, planned in commit `6e7a85c` before running:

- **Training on repaired programs** (`C-repaired`). `scripts/repair_pool.py` fixes the
  two habits behind most robust failures in the training pool, without touching
  anything else in the program: constraints re-created inside a loop become a
  `ConstraintList`, and `solve()` gets `load_solutions=False` with a conditional load
  (`or_verify.eval.repair`). After repair, 2679 of the 5600 pool samples are robust
  (828 before). `C-repaired` trains on 647 of them, the same size as `B-robust`. Each
  model is evaluated with one run, and both primary predictions were C > B.
  - **Generated families: confirmed.** Robust pass@1 is 0.874 vs 0.280, +0.594
    [0.533, 0.654], positive in every family except `knapsack` (−0.017, where B is
    already at 1.0). The secondary predictions hold as well: `commitments` goes from 0 to
    0.958, and the loop pattern drops from 663 of 840 programs to 3. The confound named
    in advance applies: the repaired set also covers `transportation` and
    `commitments`, which B's set barely has, so this does not separate learning the
    idiom from seeing the families.
  - **NL4OPT: the opposite of the prediction.** pass@1 is 0.302 vs 0.428, −0.126
    [−0.162, −0.090] (pass@8 equal). The secondary prediction holds: on the 17
    problems whose reference is infeasible, C is right in 41 of 136 samples, B in
    none. The loss comes from the idiom itself. C writes `load_solutions=False` in every
    program, but on NL4OPT it often copies the idiom wrongly. It invents
    `model.solutions.solver` (562 of 1960 programs) or adds an unconditional
    `load_from` next to the conditional one (221 programs). Those programs crash; one
    of 708 on feasible problems is right. The training examples contain neither error,
    and in the 840 generated-family programs C writes the idiom correctly every time.
    Exploratory, because the split depends on C's own output: on feasible problems,
    C's programs with a correct idiom pass 49.3% of the time (B: 46.0%). The model
    learned a block of text attached to the training prompts, not the API. Outside
    that distribution, the half-learned block crashes programs that would otherwise
    have run.
- **Integrality split, second sampling seed: not confirmed.** With the groups fixed in
  advance (`nl4opt-integrality-groups.json`) and only new NL4OPT samples for `A-matched`
  and `B-robust`, robust-only selection is ahead by +0.032 [−0.009, 0.075] on the 67
  problems that need integrality. The plan required the interval to exclude 0, and it
  does not. The other groups are −0.038 [−0.082, 0.008] (49) and −0.012 [−0.027, 0.004]
  (129). Both seeds point the same way, but neither is significant, so the "habit
  transfers" reading stays unproven.

**A crash that changes the NL4OPT comparisons (post hoc).** Found by reading the errors
of the runs above, after they had been compared. Many NL4OPT programs declare
`Var(within=D, domain=D)`. Pyomo treats the two keywords as one argument and raises
"Duplicate initialization", so the program never solves anything.
`scripts/duplicate_domain.py` counts these crashes, drops `within=`
(`or_verify.eval.repair.repair_duplicate_domain`), re-runs the program and compares
pass@1 paired by problem. In a few programs (20 to 38 per run) the two values differ,
and keeping `domain=` is then a choice, not only a fix.

| NL4OPT run | crashes | pass@1 | without the crash | difference (paired) |
|---|---|---|---|---|
| base model | 297/1960 | 0.312 | 0.393 | +0.082 [0.063, 0.103] |
| self-trained on MAMO-EasyLP | 0/1960 | 0.631 | 0.631 | 0 |
| A-base-correct | 475/1960 | 0.417 | 0.580 | +0.162 [0.132, 0.194] |
| A-matched | 458/1960 | 0.432 | 0.595 | +0.163 [0.133, 0.196] |
| B-robust | 467/1960 | 0.428 | 0.594 | +0.166 [0.136, 0.198] |
| C-repaired | 487/1960 | 0.302 | 0.418 | +0.116 [0.093, 0.140] |

None of the fine-tuning examples contain the pattern, and it is almost absent on the
generated families (1 of 840 programs, base and `B-robust`). Still, fine-tuning on
generated families raises it on NL4OPT from 15% to 23–25% of programs, while
self-training on MAMO-EasyLP removes it. On IndustryOR it is rarer (49 and 51 of 792;
+0.008 and +0.029). Two readings change:

- **"MAMO is closer to NL4OPT" explains less than it seemed.** Without this crash, the
  generated-family fine-tunes reach 0.58–0.60 on NL4OPT, against 0.631. The gap of about
  0.2 becomes about 0.04.
- **C-repaired's NL4OPT loss is not this crash:** C has it as often as B.

The comparisons between selection rules do not change: A-matched and B-robust stay
equal (0.595 vs 0.594).

**Telling the model does not remove the crash; it makes it more frequent.** A test planned
in commit `8a32cd4` added one sentence to the prompt (`--prompt v2-domain`): "In Pyomo,
`within=` and `domain=` are the same argument of `Var`: pass only one of them." NL4OPT
was run again for four models, with the same seed and settings as their v2 runs, and
compared by problem with those runs. Every prediction failed:

| model | crashes, v2 → v2-domain | pass@1, v2-domain − v2 (paired) |
|---|---|---|
| base | 297 → 439 of 1960 | −0.001 [−0.026, 0.024] |
| B-robust (primary) | 467 → 608 | −0.012 [−0.036, 0.013] |
| C-repaired | 487 → 539 | −0.037 [−0.062, −0.013] |
| self-trained on MAMO (control) | 0 → 4 | +0.017 [0.004, 0.031] |

The sentence names `within=`, and every model then writes it more often (base: in 1047
programs with v2, 1342 with v2-domain), usually next to `domain=` rather than instead of
it. The confound named in advance did not happen: the share of programs that declare
integers rose slightly for every model (base 34% → 41%). The control was meant to stay
flat and moved a little (+0.017), so the sentence also changes something besides this
crash. A negative instruction that names the mistake is not a fix for a 4B model. A
fix after generation (`repair_duplicate_domain`) or training data from NL4OPT-like
prompts (the MAMO model has the habit at 0%) both work.

## Error taxonomy

Every sample gets exactly one outcome, checked in this order (`eval/scoring.py`):
`truncated` (hit the token limit), `no_code`, `syntax_error` (`ast.parse`, never
executed), `timeout`, `killed` (memory), `runtime_error`, `no_result` (no valid
`RESULT` line), `infeasible` / `unbounded` (reported but the reference has an optimum),
`wrong_objective`, `correct`. Shares of all samples, base → self-trained:

| benchmark | runtime error | wrong objective | correct | syntax error | truncated | infeasible + unbounded | other |
|---|---|---|---|---|---|---|---|
| NL4OPT | 46.9% → 12.4% | 15.8% → 23.1% | 31.2% → 63.1% | 0.6% → 0.8% | 0.1% → 0.0% | 5.1% → 0.6% | 0.4% → 0.1% |
| IndustryOR | 54.0% → 42.3% | 20.8% → 27.8% | 15.5% → 24.0% | 1.4% → 1.5% | 4.4% → 4.0% | 3.5% → 0.4% | 0.3% → 0.0% |
| MAMO-Complex | 65.8% → 61.1% | 17.1% → 19.8% | 12.9% → 16.0% | 1.4% → 2.4% | 0.3% → 0.4% | 2.4% → 0.2% | 0.1% → 0.0% |
| OptMATH | 72.9% → 76.2% | 13.2% → 13.0% | 4.5% → 3.6% | 5.8% → 5.6% | 2.8% → 1.6% | 0.7% → 0.1% | 0.1% → 0.0% |

The base model mostly fails to produce a *running* program. After training, more
programs run to completion, so more modelling errors surface as wrong objectives instead
of crashes: fewer crashes is not the same as more correct. No correct answer in any run
came from a program that imported no solver library.

Why programs crash on NL4OPT, read from the error message (`eval/errors.py`,
`scripts/runtime_errors.py`, which prints this for every benchmark):

| cause | base | self-trained |
|---|---|---|
| `Var(within=X, domain=X)` | 297 (32%) | 0 |
| `NameError`, mostly invented classes (`ContinuousVariable`) | 259 (28%) | 3 (1%) |
| `AttributeError` | 206 (22%) | 5 (2%) |
| strict inequality `a > b` (example 2 below) | 58 (6%) | 115 (47%) |
| no solution found, and the program read one anyway | 91 (10%) | 113 (47%) |
| other | 8 (1%) | 7 (3%) |
| all runtime errors | 919 | 243 |

Self-training removes the API habits completely and none of the modelling ones. The last
row is mostly a protocol failure, not a modelling one: 17 NL4OPT problems (7%) have an
infeasible reference, and both models get 1 of their 136 samples right. In 73 (base)
and 96 (self-trained) of those samples the solver found no feasible solution, as the
reference says, and the program crashed loading one instead of printing
`"status": "infeasible"`. Advice in the prompt does not recover it (previous section).
The mechanical solve-call repair does. It turns correct answers on the infeasible
problems from 1 to 65 (base) and from 1 to 90 (self-trained) of 136, leaves the number
of correct answers on every feasible problem unchanged, and adds +0.033 [0.015, 0.053] and
+0.045 [0.022, 0.072] NL4OPT pass@1.

The loop pitfall of the follow-up section does not crash and so does not appear here.
`eval/lint.py` finds it in the source, in loops and as a repeated assignment
(`scripts/replaced_components.py`). It matches Pyomo's own warning ("Implicitly replacing
the Component attribute", kept in the stored stdout) on benchmark programs that ran to
the end: 597 programs have both, none has the warning alone, and 10 are flagged without
it (code that never ran). The pattern is in 34% of base samples on MAMO-Complex and 53%
on OptMATH, and almost none on NL4OPT, whose problems are scalar. Those samples rarely pass
(1 of 572 on MAMO-Complex), but most of them crash for other reasons first. On the
problems that have samples of both kinds, those without the pattern pass only 3.7% of the
time, so the pattern mostly marks hard, indexed problems.

## Three failures, examined by hand

Reproduced by `scripts/failure_examples.py runs/heldout/selftrain-iter2`.

**1. The model agrees with one "corrected" benchmark and not the other (IndustryOR 21).**
A clothing factory chooses weekly production of three garments, each made on its own
special equipment with a weekly fixed cost. The self-trained model answers 21,500 in
8/8 samples. SIRL's corrected release says 21,500; OptiMind's expert-cleaned release
says 24,000, for identical question text. Solving it by hand under both readings:

| reading of "weekly fixed costs for the three special equipment" | optimum | plan |
|---|---|---|
| paid only if the equipment is used (binary on/off, fixed-charge MILP) | 24,000 | 250 casual clothes only |
| always paid | 21,500 | 100 shirts, 200 casual clothes |

The problem comes from a textbook integer-programming chapter, where this is the
classic fixed-charge construct (the same binary linking as facility opening in
`problems/facility_location.py`), so 24,000 is the intended answer. The model
consistently writes the naive reading, and one benchmark release rewards it. Ambiguous
statements make some benchmark scores coin-flips between conventions. Measured across
releases (`scripts/reference_disagreement.py`), the two corrected sets disagree on 4 of
62 IndustryOR and 10 of 57 OptMATH problems with identical text.

**2. Strict inequalities (NL4OPT).** "The number of vans used must exceed the number of
minibuses" becomes `vans > minibuses`, which Pyomo rejects: an LP or MILP
feasible set must be closed. For integer variables the standard form is
`vans >= minibuses + 1`. Of the self-trained model's 243 NL4OPT runtime errors, 115 are
strict inequalities. Applying only that one-line rewrite to the 60 that have the simple
single-line form makes 44 of them exactly correct (NL4OPT 23: 160, the reference).
Self-training cannot fix this: the base model almost never writes the correct form,
so there are no verified samples to learn it from.

**3. The right answer for the wrong reason (NL4OPT 195).** A man buys pills of two
supplements to meet iron and calcium needs at minimum cost. The model declares the pill
counts as continuous variables, and its program is scored correct: the LP optimum
(8 pills of A, cost 16) happens to be integral. Raising the iron requirement from 40 to
42 exposes it:

| | iron ≥ 40 (benchmark) | iron ≥ 42 |
|---|---|---|
| model's program (continuous) | 16.0 | 16.8 (8.4 pills) |
| same program with integer variables | 16.0 | 18.0 |

A verifier that checks one objective value on one data instance cannot tell these apart.
Re-solving each program on perturbed copies of the data would.

## Limitations

- **One model, one training seed.** The intervals reflect which problems are in each
  benchmark, not variance between training runs. A second seed could move the smaller
  gains (MAMO-Complex +0.032) by a similar amount.
- **Small, noisy benchmarks.** 99–245 problems each, with documented reference errors and
  disagreement between corrected releases (example 1). A different release or a 1e-6
  tolerance changes absolute scores; the comparisons here are always on the same release
  and tolerance.
- **An easy training pool.** MAMO-EasyLP was the only openly licensed pool with answers.
  OptMATH-Train (licence unknown) and OR-Instruct-3K (CC-BY-NC) were deliberately not used.
  The held-out gains shrink as problems get harder.
- **Objective-only verification.** A program is "correct" if one number matches, which
  admits right-for-the-wrong-reason programs (example 3) and inherits reference errors
  (example 1).
- **One prompt.** Prompt v2 was chosen on the training pool's dev data (v3, a later
  one-sentence variant, is reported separately above). It names Pyomo
  first and the model uses Pyomo in 90–99% of samples, so other prompts or libraries could
  give different error profiles. Five IndustryOR problems were looked at in a smoke test
  before the prompt was fixed; all later iteration used the training pool only.
- **Sandbox strength.** Docker isolation (no network, read-only filesystem, resource
  limits, unprivileged user) is appropriate for a model's own mistakes, not for
  adversarial code; containers share the host kernel.
- **Sampling is reproducible in distribution, not byte for byte.** vLLM requests are
  seeded, but fp16 kernels are not batch-invariant.

## With far more compute

1. **A harder, openly licensed training pool**: generate word problems from parametric
   families like the stage-0 models, with optima known by construction and data
   perturbed per instance. Measure its reward-variance profile first; GRPO is worth it
   only if many groups mix successes and failures.
2. **GRPO with a staged reward** (runs → solver proves a status → objective matches → also
   matches on perturbed instances) on that pool, compared with self-training at equal
   GPU-hours.
3. **Multi-instance verification as the reward**: as a filter for supervised
   fine-tuning it helps in-distribution (two seeds) but not on held-out benchmarks
   (follow-up section). Next: as an RL reward, and on generated families closer to
   the benchmarks.
4. **Teach what the model never produces**: strict inequalities, `abs` linearisation,
   fixed-charge links. This needs signal from outside the model's own successes, e.g.
   distillation from a larger model on the training pool, or expert hint libraries.
5. **Larger bases and repeated runs**: 14B–32B models with QLoRA, several training seeds,
   and more samples per problem to tighten pass@k estimates.

## Repository

| Path | Content |
|---|---|
| `src/or_verify/problems/` | Stage 0: eleven classic OR models (LP, MILP, CP-SAT, routing), each with its formulation in the docstring and a solver-independent `check()` |
| `src/or_verify/eval/` | Stage 1: datasets, prompts, Docker sandbox, scoring, runtime-error causes, a static check for silent Pyomo mistakes, pass@k statistics, runner, report; `multi_instance.py` for perturbed-instance checks |
| `src/or_verify/families.py` | Generated word-problem families with trusted optima and perturbations |
| `src/or_verify/train/` | Stage 2: selection of verified samples, LoRA fine-tuning in fp16 |
| `sandbox/` | Image in which model-written programs run |
| `scripts/` | Measurement scripts; each prints the table it produced |
| `tests/` | `pytest`; markers `docker`, `network`, `gurobi`, `gpu` |

### Stage 0 models

| Module | Problem | What it shows (measured where noted) |
|---|---|---|
| `product_mix` | Product mix LP | Duals as shadow prices, checked as an optimality certificate |
| `transportation` | Transportation LP | Total unimodularity; cross-checked by min-cost flow |
| `knapsack` | 0/1 knapsack | LP bound, branch-and-bound, gap; DP and Gurobi cross-checks |
| `assignment` | Assignment | Birkhoff polytope: integral optimum from a continuous LP |
| `facility_location` | Capacitated facility location | Weak vs strong formulation: LP gap and node counts |
| `bin_packing` | Bin packing | Symmetry breaking; MILP vs CP-SAT |
| `job_shop` | Job-shop scheduling | Interval variables vs big-M; FT06 optimum 55 |
| `shift_rostering` | Shift rostering | Hard vs soft constraints, elastic coverage |
| `vehicle_routing` | Capacitated vehicle routing | Routing heuristic vs exact MTZ MILP |
| `energy_dispatch` | Economic dispatch, unit commitment | Prices as duals; prices with fixed commitment |
| `oncall_rostering` | On-call rostering for a physics experiment | Rest time, qualifications; min-max vs L1 vs lexicographic fairness |

### Datasets and licences

Downloaded at run time from pinned revisions, verified by SHA-256, never redistributed.

| Name | Source | Problems | Licence |
|---|---|---|---|
| `nl4opt` | SIRL corrected NL4OPT (HF `chenyitian-shanshu/ORLMBenchmark`) | 245 | Apache-2.0 mirror; NL4Opt MIT |
| `industryor` | OptiMind cleaned IndustryOR (`microsoft/OptiGuide`) | 99 | MIT; IndustryOR Apache-2.0 |
| `optmath` | OptiMind cleaned OptMATH | 128 | MIT; OptMATH Apache-2.0 |
| `mamo_complex` | OptiMind cleaned MAMO-ComplexLP | 210 | MIT; MAMO CC-BY-SA-4.0 |
| `industryor_sirl` | SIRL corrected IndustryOR (comparison only) | 100 | Apache-2.0 |
| `optmath_sirl` | SIRL OptMATH-Bench (comparison only) | 166 | Apache-2.0 |
| `mamo_easy` | SIRL corrected MAMO-EasyLP (training pool: 542 train, 100 dev) | 642 | Apache-2.0 mirror; MAMO CC-BY-SA-4.0 |

No held-out problem has word-8-gram Jaccard similarity above 0.01 with any training
problem (`scripts/contamination.py`).

## Reproducing

Hardware used: one Tesla V100-PCIE-32GB, Python 3.12. The V100 (compute capability 7.0)
needs torch's cu126 wheels and vLLM 0.9.2; newer builds dropped Volta.

```bash
# environments: the project, and vLLM in its own virtualenv (it pins its own torch)
pip install -e ".[gurobi,dev,train]" --extra-index-url https://download.pytorch.org/whl/cu126
python -m venv venv-vllm && venv-vllm/bin/pip install "vllm==0.9.2" "transformers>=4.53,<4.54"
docker build --network host -f sandbox/Dockerfile -t or-verify-sandbox:1 .

# checks
ruff check . && ruff format --check . && mypy && pytest -m "not gpu"

# stage 1 baseline
VLLM_VENV=venv-vllm scripts/serve_vllm.sh Qwen/Qwen3-4B-Instruct-2507 cdbee75f17c01a7cc42f958dc650907174af0554 &
scripts/baseline.sh Qwen/Qwen3-4B-Instruct-2507 cdbee75f17c01a7cc42f958dc650907174af0554 runs/baseline/qwen3-4b-instruct-2507

# stage 2: iteration-0 samples from the base model, then two self-training iterations
python -m or_verify.eval.run --benchmark mamo_easy --split train --n 8 \
    --model Qwen/Qwen3-4B-Instruct-2507 --model-revision cdbee75f17c01a7cc42f958dc650907174af0554 \
    --out runs/selftrain/iter0/train-samples --gen-workers 24
export CHECKPOINTS=checkpoints/selftrain RUNS=runs/selftrain VLLM_VENV=venv-vllm
scripts/self_train_iteration.sh 1 runs/selftrain/iter0/train-samples/samples.jsonl
scripts/self_train_iteration.sh 2 runs/selftrain/iter{0,1}/train-samples/samples.jsonl
scripts/baseline.sh checkpoints/selftrain/iter2/merged local runs/heldout/selftrain-iter2

# comparisons and analyses
python scripts/compare_runs.py runs/baseline/qwen3-4b-instruct-2507/nl4opt runs/heldout/selftrain-iter2/nl4opt base iter2
python scripts/failure_examples.py runs/heldout/selftrain-iter2
python scripts/runtime_errors.py runs/baseline/qwen3-4b-instruct-2507 runs/heldout/selftrain-iter2 base self-trained

# follow-up: perturbed-instance checks (serves each model in turn)
scripts/multi_instance_compare.sh checkpoints/selftrain/iter2/merged runs/multi-v2
python scripts/compare_multi_instance.py runs/multi-v2/base runs/multi-v2/selftrain-iter2 base self-trained
python scripts/integrality_wording.py runs/multi-v2/base runs/multi-v2/selftrain-iter2
python scripts/repair_loop_constraints.py runs/multi-v2/base

# follow-up: infeasible instances and prompt v3 (each with the matching model served)
python -m or_verify.eval.multi_instance --families commitments --per-family 60 --perturbations 4 \
    --n 4 --seed 0 --prompt v1 --model <model> --model-revision <rev> --out runs/infeasible/base-v1
#   ... the same with --prompt v2, and for the self-trained model
python scripts/infeasibility_handling.py runs/infeasible/*/
python -m or_verify.eval.run --benchmark mamo_easy --split dev --n 8 --prompt v3 \
    --model <model> --model-revision <rev> --out runs/prompt-v3/dev-base
python -m or_verify.eval.run --benchmark nl4opt --n 8 --prompt v3 \
    --model <model> --model-revision <rev> --out runs/prompt-v3/nl4opt-base
python scripts/compare_runs.py runs/baseline/qwen3-4b-instruct-2507/nl4opt runs/prompt-v3/nl4opt-base
python scripts/replaced_components.py runs/baseline/qwen3-4b-instruct-2507/*/
python scripts/repair_infeasibility.py runs/infeasible/base-v1 runs/infeasible/selftrain-v1 \
    runs/baseline/qwen3-4b-instruct-2507/nl4opt runs/heldout/selftrain-iter2/nl4opt

# follow-up: multi-instance training signal (base model served for the pool)
python -m or_verify.eval.multi_instance --seed 1000 --per-family 100 --perturbations 4 --n 8 \
    --model <model> --model-revision <rev> --out runs/multi-reward/pool-base
python -m or_verify.train.sft --multi-run runs/multi-reward/pool-base --accept robust \
    --base-model Qwen/Qwen3-4B-Instruct-2507 --revision <rev> --out checkpoints/multi-reward/B-robust
#   ... --accept robust coincidental, with and without --max-examples 647
python -m or_verify.eval.multi_instance --seed 2000 --per-family 30 --perturbations 4 --n 4 \
    --model <checkpoint>/merged --model-revision local:<hash> --out runs/multi-reward/eval-B-robust
python scripts/compare_multi_instance.py runs/multi-reward/eval-base runs/multi-reward/eval-B-robust
#   held-out: or_verify.eval.run --benchmark nl4opt (and industryor) for each checkpoint; seed 1:
#   the same sft commands with --seed 1
python scripts/integer_declarations.py runs/multi-reward/heldout-*/nl4opt
python scripts/integrality_relaxation.py runs/baseline/qwen3-4b-instruct-2507/nl4opt \
    runs/heldout/selftrain-iter2/nl4opt runs/multi-reward/heldout-A-base-correct/nl4opt \
    --compare runs/multi-reward/heldout-A-matched/nl4opt runs/multi-reward/heldout-B-robust/nl4opt

# follow-up: repaired training pool and the fixed integrality split (waits for a free GPU)
bash scripts/followup_runs.sh repaired integrality
python scripts/compare_multi_instance.py runs/multi-reward/eval-B-robust runs/multi-reward/eval-C-repaired
python scripts/compare_runs.py runs/multi-reward/heldout-B-robust/nl4opt \
    runs/multi-reward/heldout-C-repaired/nl4opt
python scripts/integrality_relaxation.py --groups runs/multi-reward/nl4opt-integrality-groups.json \
    --compare runs/multi-reward/heldout-A-matched-seed1/nl4opt runs/multi-reward/heldout-B-robust-seed1/nl4opt
python scripts/duplicate_domain.py runs/baseline/qwen3-4b-instruct-2507/nl4opt \
    runs/heldout/selftrain-iter2/nl4opt runs/multi-reward/heldout-*/nl4opt

# follow-up: prompt v2-domain on NL4OPT for four models (waits for a free GPU)
bash scripts/followup_runs.sh domain-hint
python scripts/compare_runs.py runs/multi-reward/heldout-B-robust/nl4opt runs/domain-hint/nl4opt-B-robust
#   ... and the same for base, C-repaired and the self-trained model against their v2 runs
python scripts/duplicate_domain.py runs/domain-hint/nl4opt-*
python scripts/integer_declarations.py runs/baseline/qwen3-4b-instruct-2507/nl4opt runs/domain-hint/nl4opt-base
```

Each run directory holds `samples.jsonl` (every completion, program output and outcome)
and `run.json` (model and revision, dataset URL and SHA-256, prompt hash, sampling
settings, sandbox image, package versions, the git commits that produced the samples,
and the metrics).

## Licence

MIT.
