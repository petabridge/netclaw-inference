# Flash 1214 qualification image

Run **Verify Flash 1214 ARM64 image** from `master`. Leave the checkbox
clear for a read-only offline check. To prepare a hardware test, select
`publish_candidate` or dispatch the workflow explicitly.

```sh
gh workflow run verify-flash-1214.yml --ref master -f publish_candidate=true
```

The publication job uses the protected `inference-image-build` environment.
It builds an ARM64 OCI layout including BuildKit provenance and SBOM, checks
the local image and three-rank launcher offline, then logs in to GHCR. It
copies the entire checked layout with digest preservation and compares the
registry digest to BuildKit metadata. The job summary records the digest
reference to use on all three ranks. It never writes a release or floating tag.

Only the disabled Flash 1214 v130 manifest is eligible. A different existing
digest at the commit tag stops publication. Check the earlier run's summary
before retrying, since attestations can change on rebuild. Unexpected registry
lookup errors also stop publication. The workflow serializes its own runs.
It cannot prevent an independent registry administrator from changing a tag.

Hardware qualification, enabling the standard build, promotion and deployment
remain separate. The standard build and promotion scripts continue to reject
the disabled manifest.

Run `bash .github/tests/flash-1214.sh` from the repository root to exercise
the publication guards locally with a simulated registry.
