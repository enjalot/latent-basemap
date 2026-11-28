# Tiny round 2 check receipt

Executed only `round2_checks.py`, using the standard library, nice 19, one process, `CUDA_VISIBLE_DEVICES=''`, OMP/OpenBLAS/MKL/NumExpr thread counts 1 and a 256 MiB address-space limit. No corpus, trained model, source graph, queue, CUDA library or network was opened by the program.

The final check passed in about .0053 seconds. `/proc/self/status` reports current-executable VmHWM 12,956 KiB and VmPeak 20,556 KiB. The separately recorded `getrusage(RUSAGE_SELF).ru_maxrss` is 541,220 KiB, inconsistent with that current executable's measured address-space peak and imposed limit; the receipt retains that execution-history counter instead of mislabeling it as this tiny program's current memory use. The limits were set before any arrays or fixtures; the program uses only small Python lists/dictionaries.

The first receipt is preserved as `round2-checks-first-run.json`. Its arithmetic and gradient checks passed, but its utility grid spaced outcomes by .25 while allowing only .1 prediction errors; that grid never produced a mistaken selection. The final fixture uses some .1-spaced outcomes and asserts that a mistake occurs. It now exercises regret .2 while verifying the `2 eta+.01` upper bound in all 3,375 enumerated cases. This strengthens a narrow algebra check; it does not validate learned selector accuracy.

The final scalar finite-difference errors are below 2.6e−10. The fixtures also show equal-total-budget union recall 1 versus individual-view recall 1/3, and a strict preferred-view flip from recalls (1,.5) to (0,.5) after only adding references. All old canonical coordinates remain fixed. No corpus-level conclusion is drawn.
