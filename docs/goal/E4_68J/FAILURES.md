# J3 numerical incident

j68source1 stopped before the first checkpoint at the nonfinite gradient guard.
The dependent evaluator did not start. We reproduced NaN gradients on CPU with
one positive motion weight of 1e-39 in eight entries. That test is consistent
with a reciprocal overflow. The failed job did not record an offending ray.
For positive peak M, both numerator and denominator of the conditional moment
are divided by M before evaluating the ratio. The original peak still multiplies
the result. Zero support remains zero. No minimum support cutoff, clipping
change, data change or loss change. Added a finite-backward regression.
j68source2 is a fresh full run, same seeds and hardware class.

J2 reviewer requested both donor directions for matched mass. j68read2 reuses
the frozen edits, reports both and splits alarm crossings relative to each
endpoint separately. A hybrid intervention has no independent physical ground
truth. The two tables only describe agreement relative to the named endpoint.
