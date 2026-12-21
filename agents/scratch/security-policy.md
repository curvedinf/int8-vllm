# Project disclosure policy

The pre-commit security gate pauses on uncovered findings for an explicit
user disposition; existing occurrence is not consent.

Record user-approved permissions by information type, purpose, and conditions,
not by exempting files, paths, globs, or scanner rules; every file remains
inspectable. Do not retain sensitive values here.

On 2026-10-15, the user directed redaction of the local account paths identified
in four historical experiment-ledger entries during the Bolt profiling report
gate. Those entries use generic model/checkout placeholders instead. This
decision grants no permission to disclose local account paths elsewhere.

On 2026-10-16, the user directed replacing the existing account-specific
offload flag-directory path with a checkout-relative path. This is a removal
decision, not permission to disclose account paths. Existing Git history is
unchanged.

On 2026-10-19, the user explicitly approved using their configured Git name
and email as author and committer attribution for the decoder INT8 changes
being committed and pushed in int8-vllm and the sibling int8-aiter repository.
This approval covers these commits only, not contact details in file content
or other disclosures. No identifying values are recorded here.

On 2026-11-25, the user directed that the empty-API-key change for issue #3
be committed and pushed to main when complete. This approves the configured
Git name and email as author and committer attribution for that commit only.

On 2026-11-25, the user directed that Inkling be configured with the best
configuration, its Dockerfile tested, and the result pushed ("push it"). This
approves the configured Git name and email as author and committer attribution
for the commits carrying that work, in int8-vllm and in the sibling int8-aiter
repository (the routed-expert and tabulated-SwiGLU kernels the recipe loads),
only. It does not approve contact details in file content, local account paths,
or any other disclosure.

On 2026-11-26, the user approved the configured Git name and email for
attribution on the Inkling service recovery commit and publication to main
with the two preceding Inkling fixes. This permission covers Git metadata.

On 2026-11-29, the user directed that the Inkling 2 Mini recipe revert to
the DSpark drafter (DFlash2 left opt-in) and that the pending DFlash2
integration work be committed and pushed to main. This approves the
configured Git name and email as author and committer attribution for those
commits only. The new trainer's account-specific model paths were replaced
with home-relative paths before the commit, a removal decision that follows
the 2026-10-16 precedent and grants no disclosure permission.

On 2026-11-29, the user directed that the scratch note recording the DSpark
default and the power-service state be committed and pushed to main. This
approves the configured Git name and email as author and committer
attribution for that commit only.

On 2026-12-05 the user directed running the Qwen4 optimization experiments and
committing and pushing the ones that work well, and on 2026-12-06 to continue
the optimization loop. This approves the configured Git name and email as
author and committer attribution for the commits carrying that work, in
int8-vllm and in the sibling int8-aiter repository (the user's upstream tuning
commits integrated onto its main). It does not approve contact details in file
content, local account paths, or any other disclosure.

On 2026-12-19 the user directed full implementation of the Muse Glimmer 1.5
INT4 recipe plan (`glimmer15`), whose completion is defined as pushing to main
in int8-vllm and the sibling int8-aiter repository. This approves the
configured Git name and email as author and committer attribution for the
commits carrying that work, in both repositories. It does not approve contact
details in file content, local account paths, or any other disclosure.

On 2026-12-21 the user directed adding the `default` served-model-name alias to
the MI100 recipe launchers and installing and starting the Muse Glimmer 1.5
service, with the commit kept local on `main`. This approves the configured
Git name and email as author and committer attribution for that commit only.
It does not approve contact details in file content, local account paths, or
any other disclosure.

On 2026-12-21 the user directed renaming the Glimmer 1.5 served model ID to
`muse-glimmer` for consistency with the other MI100 recipe services, and then
selected commit-and-push-to-main for the change. This approves the configured
Git name and email as author and committer attribution for that commit only.
It does not approve contact details in file content, local account paths, or
any other disclosure.
