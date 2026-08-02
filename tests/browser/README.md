# Browser coverage

Run the browser smoke suite with the workspace's bundled Playwright runtime:

```bash
python3 /path/to/webapp-testing/scripts/with_server.py \
  --server "python3 server.py" \
  --port 4173 \
  -- node tests/browser/test_workspace.mjs
```

If the local Node runtime does not resolve Playwright automatically, set
`PLAYWRIGHT_MODULE_DIR` to the directory containing the `playwright` package.
The suite records screenshots under `/tmp/blackbox-browser-evidence` by default,
checks the full navigation journey, exercises every intentional state, and
fails on console errors or failed network requests.

The server surface check runs against the same local server:

```bash
python3 /path/to/webapp-testing/scripts/with_server.py \
  --server "python3 server.py" \
  --port 4173 \
  -- python3 tests/integration/test_server.py
```
