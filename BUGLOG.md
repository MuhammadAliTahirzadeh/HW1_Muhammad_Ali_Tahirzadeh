# Bug log

- Setup defect: the initial scaffold commit contained a five-character `AGENTS.md` instead of the marked instructions. How found: a file-size check immediately after the commit. Fix commit: `54ac5fc`.
- Test defect: the first model test run measured loss with each input token also used as its target, so weight tying made the result 6.5988 instead of the expected near-uniform value; the source scanner also included one whole banned word as a string fragment. How found: the first pytest run had two failures. Fix commit: `342146e` uses offset targets and splits that scanner spelling across fragments. The model implementation itself was not changed for this issue.
