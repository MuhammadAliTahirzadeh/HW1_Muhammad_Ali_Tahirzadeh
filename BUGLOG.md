# Bug log

- Symptom: the initial scaffold commit contained a five-character `AGENTS.md` instead of the marked instructions. How found: a file-size check immediately after the commit.
- Fix: extracted the last (actual block) marker occurrences rather than the marker names mentioned in the bootstrap instructions. Fix commit: `54ac5fc`.
