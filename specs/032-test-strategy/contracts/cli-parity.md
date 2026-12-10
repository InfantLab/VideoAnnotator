# Contract: CLI parity (`tests/release/cli_parity.yaml`)

A list of the viewer's actions, each with the CLI command that does the same and prints JSON, or a
reviewed reason it has none.

```yaml
- action: Run Ask AI's question on a whole video   # required, the researcher's words
  page: Ask AI                                    # required
  command: videoannotator job submit              # either this…
  gap: …                                          # …or this, with the reason
  routes: [POST /api/v1/ask/runs]                 # API routes the action uses
```

`tests/release/test_cli_parity.py` fails when:

1. an entry has both or neither of `command` and `gap`, or an empty reason;
2. a `command` doesn't exist (`--help` exits non-zero) or has no `--json` option;
3. a route called in `viewer/src/api/client.ts` appears in no entry's `routes`.
