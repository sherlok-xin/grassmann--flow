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
