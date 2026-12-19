# What the old teacher ranking hides

At the start of this follow-up, the full-data claim is untested. On
the previously inspected 256 dev examples the 1.7B teacher is worse in
aggregate but better than CE-42 away from the end marker on both tasks.
A possible explanation is a collision in the frozen head, not globally
inferior content predictions. A scalar repair, a native-token swap and
a context-dependent output correction distinguish confidence, naming
and context. Corrected decoding does not itself establish better KD.

Full development: the bound alone excludes beating CE at the observed
conditional content loss on Smol, not SAMSum. The scalar accounts for
99.02% and 98.55% of Row gains. It wins gold-end top-1 but loses total
likelihood to Row. Native output swapping makes likelihood worse.
See results/bound.csv, teacher_dev.csv and dev_pairs.csv. These do not
measure held-out student gains under the new teacher.

Locked test: in all six original KD/CE pairs, KD wins on non-final
positions but loses overall. With Row, ordinary KD beats CE on all three
SAMSum starts, and Current overtakes Gate on all three. Changing teachers
helps ordinary KD most in NLL, not in student generation. The Smol
sensitivity pair retains its ordering. Neither additional task replication
nor a scalar-vs-Row student comparison is available.

Post hoc replay: Row keeps exact prefixes of the original greedy outputs
on 256/256 prompts. Against permuted lengths, mean ROUGE-L improves by
0.09258 on Smol and 0.06731 on SAMSum. Precision rises but recall falls
on both. See results/prefix_audit.json and results/component_intervals.csv.
