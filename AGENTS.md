# EEGDash agent policy

Read [CONTRIBUTING.md](CONTRIBUTING.md) for project setup and review commands.

1. **Prove the problem at a public entry point.** Trace the CLI, library call or
   documented workflow to the code that owns the behavior. Reproduce the issue
   before changing it and repeat the same check afterward.
2. **Delete first.** Challenge every proposed option, helper and dependency.
   Check EEGDash and the standard library for an existing implementation.
   Use public MNE and MNE-BIDS APIs for their formats, Braindecode for model
   preprocessing and position banks where its contract matches, NumPy for array
   operations, and the supported Hub and AWS clients for transfers. When existing
   APIs fall short, keep the workaround at its caller and document the limitation.
3. **Keep one path per operation.** Share implementations across CLI and Python.
   A new function must own an invariant, express a distinct domain operation,
   or remove meaningful duplication. Reject pass-through wrappers, one-caller
   factories, hypothetical provider interfaces, and flags without callers.
   Prefer straight-line code and readable guard clauses. Report the net change
   in code and the functions or branches removed in a pruning PR.
4. **Keep release facts with the release.** Put dataset membership, licences,
   holdouts, and recipe values in versioned data. Derive counts from the release
   metadata and keep one source of truth. Preserve provenance and explain
   version changes that alter samples, coordinates, or preprocessing.
5. **Preserve the contract.** Review current callers and data already on disk.
   Keep input validation, failure messages, retries and completion checks.
   A failed write must leave readable state and be safe to retry. Compare
   representative outputs before and after a behavior-preserving refactor.
   Document intended changes to public commands, formats, or outputs.
6. **Keep tests small and discriminating.** Parameterize cases that exercise
   the same contract. Reuse realistic fixtures and test through the entry
   point callers use. For every removed or merged regression assertion, show
   which retained test fails when the guarded behavior is broken.
7. **Review the diff and show evidence.** Keep each hunk tied to the task.
   Keep docstrings that explain constraints, units, shapes, provenance, and
   failure behavior. Remove prose that repeats the code. Report test commands,
   pass and skip counts, and any claims that remain unverified. Check the
   reviewed revision and its CI status before merge.
