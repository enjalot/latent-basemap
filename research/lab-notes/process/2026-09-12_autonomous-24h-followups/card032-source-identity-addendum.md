# Card032 pre-launch source-identity clarification

The 319GB raw encoder arrays are identified before launch by frozen file fingerprints (size, nanosecond mtime, device and inode), array shape/dtype, and source-manifest hashes. Every actually processed raw FP16 chunk is hashed and recorded in the resumable progress history; the independent complete-reference CPU audit checks all of those hashes against a second raw pass. The producer checks source fingerprints before and after the run. Resume binds the entire release, model hashes and completed-output hashes.

This is not a claim that an existing whole-file cryptographic digest was supplied by the corpus manifest. A source change or raw-chunk audit mismatch prevents public interpretation. No query, model, metric, reference membership, threshold or GPU cap changed. This clarification is frozen before the first GPU operation.
