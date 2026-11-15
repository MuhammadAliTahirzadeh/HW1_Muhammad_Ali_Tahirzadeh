# Bug log

- Symptom: the first scaffold commit contained a five-character `AGENTS.md` instead of the marked instructions. How found: a file-size check immediately after the commit.
- Fix: extract the last (actual block) marker occurrences rather than the marker names mentioned in the bootstrap instructions. The correction is committed separately; see the following commit for its hash.
