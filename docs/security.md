# Security

The full threat model, sandbox limitations, and secret-handling policy
live in [`SECURITY.md`](../SECURITY.md) at the repository root (GitHub
surfaces that file specially, so it's kept as the canonical copy rather
than duplicated here).

Short version: the `filesystem`, `calculator`, and `search` tools never
leave the Python process. The `shell` tool runs a real subprocess under an
allow-list, empty environment, temp directory (every path argument confined to
it), and timeout — process-level
restriction, not container isolation. See `SECURITY.md` for exactly what
that does and does not protect against before extending the allow-list or
pointing it at anything beyond the bundled benchmark suite.


## Text tool

`text` (`arl/tools/text.py`) gives agents grep/count/head/tail/replace over
files in the virtual filesystem. It never touches the host disk. Patterns
are Python regular expressions capped at 200 characters; Python's `re` has
no timeout, so the cap is the only guard against catastrophic backtracking
and a determined pattern can still be slow.
