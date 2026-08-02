# Deployment

## Local

The local server is the reference development environment:

```bash
python3 scripts/build_demo_artifact.py
python3 scripts/check_demo_artifact.py
python3 server.py
```

It serves the static app and redacted payload only. `/health` returns a small health document; the evaluation artifact and source/test directories return 404.

## Vercel preview

The static `app/` directory is self-contained and can be deployed as a Vercel preview:

```bash
vercel deploy app -y
```

The deployment should be treated as a preview until its public URL is reviewed. The interface includes the GitHub link and fixed-seed provenance in the page footer.

Current verified public URL: <https://blackbox-generalization-lab.vercel.app>.

## Release checks

Before sharing a URL, run the unit tests, artifact validator, JavaScript syntax check, local browser suite, and a manual visual pass at desktop and mobile widths. Confirm that the deployed URL serves the redacted payload and does not expose the evaluation artifact.
