# EEGDash maintenance and continuity, 2027–2031

**Proposed plan · 25 December 2026 · first review due March 2027**

This plan covers five calendar years. The dates below are targets for the
maintainers to review. Funding, staffing and hosting through 2031 have not
been confirmed. See [the maintenance issue](https://github.com/eegdash/EEGDash/issues/590)
for assignments and decisions, [releases](https://github.com/eegdash/EEGDash/releases)
for published versions and [test runs](https://github.com/eegdash/EEGDash/actions/workflows/tests.yml?query=branch%3Adevelop)
for current checks.

## Getting help and joining the team

[Report a reproducible problem](https://github.com/eegdash/EEGDash/issues/new)
with the package version, operating system, public accession, expected result
and smallest example. Keep participant information and credentials out of issues.
For a suspected vulnerability or exposed data, contact a project author
privately using the [package contacts](pyproject.toml). Send a brief description
first and agree on a secure channel before sharing sensitive details.

Start with an issue, a failing example or a documentation correction.
[CONTRIBUTING](CONTRIBUTING.md) explains the checks. To take responsibility for
a component, ask to shadow its maintainer through a review and a release or
restore. A current maintainer should confirm the handover in the maintenance
issue and grant only the access needed for the role.

## Responsibilities and decisions

Each area needs a primary maintainer and a backup. Record a name only after
the person accepts. Until then, mark the role open. The project currently
lists collaborators at UC San Diego and Ben-Gurion University. Institutional
affiliation alone does not establish responsibility for a service.

| Area | Primary responsibility | Backup check | Assignments |
| --- | --- | --- | --- |
| Python client and readers | Review changes, publish versions and document effects on signals | Build a release and reproduce a reader test | Open |
| Catalog and ingestion | Reconcile source listings, exclusions and published records | Regenerate a snapshot and compare IDs | Open |
| API and website | Monitor availability, publish incident updates and maintain deployment access | Restore a service from a documented backup | Open |
| Corpus and mirrors | Track versions, checksums, licences and attribution | Verify a staged selection without network access | Open |

The proposed review cycle is weekly issue triage and a quarterly public
update. Prioritize incorrect samples, labels, permissions and data loss.
If the primary maintainer is unavailable, the backup takes over. If both
are unavailable, escalate to repository administrators and pause affected
releases until a replacement can verify them.

For changes to a reader, repair rule or label mapping, ask a second
contributor to check the original failure, reference result and any loss of
samples or events. Record approval, dissent and the release decision in the
pull request. If a released result is wrong, identify affected versions and
studies, publish a warning, and provide a rollback or corrected version.
Keep sensitive incident details private.

## Annual milestones

| Year | Evidence to publish |
| --- | --- |
| 2027 | Confirm owners, backups, service hosts and funded periods. Record unfilled roles and establish a baseline for unanswered requests and first human replies. |
| 2028 | Have a second maintainer reproduce a release and restore a small catalog selection offline. Publish the commands and any missing files. |
| 2029 | Recheck reader compatibility and licensing. Compare a frozen selection with the current catalog and explain changes in membership or labels. |
| 2030 | Rehearse transfer of a release and a service to backups. Record access gaps, recovery time and the resources needed to continue. |
| 2031 | Publish the next support period, a transfer agreement or a retirement schedule, with a tested way to retrieve the last verified release. |

Each March, update this file through a pull request with the review date,
responsible roles, confirmed support periods and links to the previous
year’s results. Mark missed targets and give a revised date. Report open
requests without a human reply alongside response times. Separate client
coverage from network tests and viewer checks.

## Baseline and repeatable checks

On 25 December 2026, 8 of 80 open issues had authors with GitHub association
`NONE`. Three had a public reply from a project member within an hour.
Five had no comments (#126, #234, #401, #402 and #403). This snapshot
excludes closed issues and replies on other channels. Association is a proxy
for role and can change. Check the accounts for automated posts before
reporting human response times.

To repeat the count with GitHub CLI and jq, list the issue number, opening
time and first member reply in UTC. A blank last field means no such reply.

```bash
gh api --paginate 'repos/eegdash/EEGDash/issues?state=open&per_page=100' \
  --jq '.[] | select(.pull_request == null and .author_association == "NONE") | .number' |
while read -r number; do
  gh issue view "$number" -R eegdash/EEGDash --json number,createdAt,comments |
    jq -r '[.number, .createdAt, ([.comments[] | select(.authorAssociation == "MEMBER") | .createdAt] | min)] | @tsv'
done
```

The [25 December client run](https://github.com/eegdash/EEGDash/actions/runs/51794404840)
covered 94.98% of lines and 91.09% of branches. The matching local run
covered 200/230 branches in `eegdash/io/`, 337/394 in `eegdash/dataset/base.py`
and 187/200 in `eegdash/dataset/io.py`. These results exclude the viewer and
opt-in network suite. Use the [coverage command](CONTRIBUTING.md#running-tests)
to inspect individual files.

## If a service becomes unavailable

1. Record the affected service and last successful publication in the issue
   tracker. Pause publication if the integrity of new records is uncertain.
2. For discovery, use a saved catalog export and its
   [manifest](https://data.eegdash.org/api/eegdash/catalog/lock.json).
   A remote catalog URL still requires a working server. Keep a local copy
   of the selection, source versions, terms and required recordings.
3. Follow the [offline example](examples/how_to/how_to_work_offline.py).
   Check recording IDs, sidecars, sample values and event indices against
   the saved selection. Observe the [integrity limits](INTEGRITY.md).
   Record missing hashes and unavailable inputs in the
   [restore drill](https://github.com/eegdash/EEGDash/issues/587).
4. Before resuming publication, have the backup verify the restored export
   and compare it with the public API. Publish the outcome and remaining gaps.

If support ends early, begin the 2031 handover immediately. Announce the
last supported release, affected endpoints and migration dates in the README
and release notes. Preserve source, environment instructions, permitted
metadata and checksum manifests. Link the [software archive](https://doi.org/10.5281/zenodo.20646753)
and the exact [release tag](https://github.com/eegdash/EEGDash/releases/tag/v0.9.1)
for the 2026 baseline. Source archives retain their own access and licensing
rules. A software archive cannot guarantee continued access to recordings.
