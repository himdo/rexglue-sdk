# Critical section regression

Run from the SDK root with Python 3, a C++23 compiler using a Clang-compatible command line and the platform C++ runtime. A Windows developer shell must supply the SDK and compiler include and library paths. The working tree must contain the updated lock implementation.

```sh
python -B tests/regression/critical_section/check.py --base HEAD
```

This command assumes the changes are still uncommitted. After committing, replace `HEAD` with the revision before the change. A source archive without Git history can use `--reference` with the original `xboxkrnl_rtl.cpp`. Use `--cxx` to choose the compiler and `--flag=-fuse-ld=lld-link` or similar to append individual compiler flags.

The driver compiles the reference and candidate critical-section code in separate namespaces, using the SDK's own dispatch-header layout, mapped pointers, endian conversion and platform atomic primitives. It adds two deterministic scheduling hooks and counts spin-loop CAS calls without replacing their implementation. Missing or ambiguous source anchors stop the test. The temporary translation unit is passed to the compiler on stdin.

The checks cover the following cases.

- All 256 encoded spin budgets, selected rounding and unsigned overflow boundaries, free locks, contention, recursion, failed try-entry and a release before the final increment.
- A release at each of 4,096 probe positions, with and without immediate acquisition by another owner, and full comparison of all 28 bytes of the resulting guest lock.
- A forced two-thread handoff on each implementation. A six-thread stress test exercises the updated owner handling, actual mutual exclusion, wakeup balance, recursive entry and a protected payload at four spin budgets.
- The x86-64 Clang/GCC path also checks the number of exclusive attempts under uninterrupted contention and checks the alignment guard.

The scheduler adapter supplies guest thread IDs and a single auto-reset-style semaphore for the one lock under test. It checks the wait and signal arguments. It cannot verify the guest dispatcher, kernel scheduling fairness or timing. The reference runs controlled handoffs only, because its owner field lacks atomic synchronization during unrestricted contention.

The check requires no game files and creates no permanent binary.
