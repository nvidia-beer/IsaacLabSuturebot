# Actor velocity dropout for feedback labels

Optional `--velocity-dropout-probability P` applies only when fitting a schema 2
feedback-reference dataset. The default is zero. For each sampled actor batch,
independent Bernoulli draws select rows with probability `P`; selected rows have
all six raw velocity features at columns **7–12** (Python slice `7:13`) set to
zero before observation normalization. The actor still sees original physical
observations in the other rows. A fixed seed makes the augmentation reproducible.

`FeedbackReferenceController` uses measured needle pose and commanded servo pose,
so its clean action label is invariant to those velocity features. The labels
therefore remain unchanged. This is synthetic actor-observation augmentation,
not a newly simulated trajectory or evidence of physical recovery. It creates
neither new physical rewards nor new critic targets. The critic always sees the
original physical observation and stored discounted return. The NPZ dataset is
unchanged, and runtime observations retain all 43 original feature positions.

Clock-reference and legacy datasets are rejected when dropout is nonzero.
Although the clock controller does not read velocity directly, its labels depend
on elapsed time absent from the policy observation; this option is scoped to the
explicitly pose-based feedback labels. Provenance records the probability,
feature slice and synthetic actor-only semantics.

The initial masked clock-reference model illustrates the motivation. On recorded
states, zeroing angular velocity alone increased action MSE from 0.000173 to
0.07031. Before first entry its mean forward angular command fell from 0.397 to
0.0305, versus a reference value of 0.403. These are counterfactual CPU probes,
not physical rollouts. The same model's physical evaluation timed out in all
eight worlds without entering. Dropout is an experiment to reduce that dependency;
only new closed-loop physical evaluation can establish whether it helps.
