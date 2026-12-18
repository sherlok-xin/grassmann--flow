# What the old teacher ranking hides

At the start of this follow-up, the full-data claim is untested. On
the previously inspected 256 dev examples the 1.7B teacher is worse in
aggregate but better than CE-42 away from the end marker on both tasks.
A possible explanation is a collision in the frozen head, not globally
inferior content predictions. A scalar repair, a native-token swap and
a context-dependent output correction distinguish confidence, naming
and context. Corrected decoding does not itself establish better KD.
