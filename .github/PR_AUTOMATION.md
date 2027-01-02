# Pull request automation

This repository uses native, **maintainer-opt-in GitHub auto-merge** with the existing
strict status checks and review rulesets. The branch updater does not approve,
enable auto-merge on, or merge any pull request. A maintainer must review the
current changes before enabling auto-merge on an individual PR (prefer squash to
respect linear history). The Code Review Policy currently requires thread
resolution, but zero approving reviews; GitHub cannot enforce a manual review
unless an approval count is separately configured. Never use admin bypass as
part of automation.

## Activate the branch updater

1. Create a dedicated private GitHub App, installed **only** on this repository.
   Grant repository Contents read/write and Pull requests read (metadata
   read is implicit). No Administration, Actions, Workflows, organization
   permissions or ruleset bypass grants. Do not reuse an administrator PAT.
2. Create the repository Actions environment `pr-branch-sync` and restrict its
   deployment branches to the exact protected `main` branch. Do not make the
   private key a repository-wide secret.
3. Set repository Actions variable `PR_SYNC_APP_ID` to the app ID, and set
   **environment** secret `PR_SYNC_APP_PRIVATE_KEY` to the app's private key.
   Keep the key out of logs and source; rotate it regularly.
4. After the workflow is merged, manually dispatch **Keep PR branches current**
   from main, leaving dry run enabled to inspect the run summary. Then dispatch
   again with dry run disabled to exercise a same-repository test PR. Verify
   required CI and Security workflows run against the new SHA.

Without either the variable or the private-key secret, the workflow is read-only. Pushes to main and hourly
reconciliation will request updates after credentials are provisioned.
GitHub App installation tokens are short-lived and revoked at the end of the
job. They allow PR synchronize events to trigger normal CI without an
automation-token approval requirement. First-time external contributors remain
subject to GitHub's normal workflow approval settings.

## Safety and limitations

- Only open, non-draft PRs into main from this repository are eligible. GitHub
  merges the explicitly revalidated main commit SHA into the named PR head
  branch through the repository merge API, never following a mutable PR base.
  The PR's state, base, head ref and both SHAs are rechecked immediately before
  the request. GitHub does not offer an atomic PR-metadata condition on this
  API: a retarget or concurrent push after that check can still cause a main
  synchronization commit on the previously verified branch, but cannot cause
  a merge from another base or overwrite existing commits. No force push, no
  direct write to main, no conflict resolution, no execution of PR code.
- Fork PRs are deliberately not written to by the repository-scoped app.
  Their authors can sync their PR branches, or an authorized maintainer can
  use GitHub's Update branch button when the author has granted permission.
  The updater reports skipped forks in its run summary.
- Conflicting or temporarily unknown mergeability is skipped; transient API
  failures are reported and retried on subsequent runs. Branch protection
  rejection is not bypassed.
- Existing mandatory CI and Security checks, strict up-to-date requirement,
  linear history, and admin-only review bypass remain unchanged. SonarQube
  currently scans trusted main commits after CI and enforces its quality gate
  in that workflow; it is not a required pre-merge PR status. Do not expose
  SonarQube credentials to untrusted fork code to turn it into a PR gate.
- Native merge queues are not available for individually owned repositories.
  If the project moves to an organization, prepare required workflows for
  `merge_group` and validate all required checks before enabling a queue.
