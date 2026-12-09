# Handoff — HIP Mastery session (as of 2026-12-09)

Read this first, then `PLAN.md` for the full curriculum/checklist.

## Progress
- **Phases 1-5: done.** Fully annotated inline in `PLAN.md`, unchanged.
- **Phases 6-10: written into `PLAN.md` this past session** (new curriculum, not yet started except Phase 6 below). Mined from `../MLSE.LIB.Git.Training-master` (numbered training modules) and `../mergesort` (capstone reference). Covers atomics/occupancy, FP precision + cross-lane intrinsics, hipRTC + debugging practice, advanced multi-tile MFMA, and a capstone GPU merge sort.
- **Phase 6 (Atomics & Occupancy): in progress.**
  - Scaffolded `/home/AMD/smahto/hip_mastery/histo_bench.cpp` — contains the reference `FauxHisto` (racy `++`) / `SimpleHisto` (`atomicAdd`) kernels verbatim from the training repo, plus TODOs for the user to write themselves: a race demo, a timed bin-count-sweep benchmark (decoupled block size from `binCount`, unlike the original's `<<<arraySize/binCount, binCount>>>` coupling — flagged to user, no objection raised yet), and an optional host-reference correctness check.
  - User chose to **read first**: pointed to `amd-rocm-optimization-guide/docs/patterns/examples/histogram.rst` (confirmed real, complete 365-line tutorial — naive global atomics → LDS/shared-memory atomics → private-per-block-slice to eliminate global atomics entirely) for the atomics half, and the existing `PLAN.md` Phase 6 link (ROCm Occupancy API docs) for the occupancy half. User has **not yet written any code** in `histo_bench.cpp` — next session should pick up there.

## Side task: publish `hip_mastery` as a public GitHub repo — in progress, not yet pushed
User wants a public repo for **this folder only** (not `../mergesort` or `../MLSE.LIB.Git.Training-master` — those aren't the user's own authored work). Pattern confirmed normal at AMD via an example personal account (`deeksha-amd`, public repos of own projects/forks).

**Decisions already made (don't re-ask):**
- GitHub account: **`smahto-amd`**, repo name: **`hip_mastery`**, visibility: **public**.
- Scrub internal-infrastructure mentions before pushing: **done** — `PLAN.md` redacted in 3 places (internal SLURM cluster node name → "internal GPU cluster node", internal cluster module path → "a full ROCm 7.2 install from a cluster-wide module path", and the MI400-specific 320 KB SMEM figure sourced secondhand from a colleague's README → generalized to "the per-target SMEM-budget branch for different hardware generations"). Verify with `grep -n "ctr-rack33\|cluster/apps\|MI400" PLAN.md` — should return nothing sensitive.
- Exclude from git entirely (not redact, just don't track): `.rocprofv3/` (empty profiler dir) and `ctr2-alola-login-03.adc.amd.com/` (named after an internal AMD hostname, contains rocprofv3 `.db` result files — internal infra naming, shouldn't be public).

**Remaining steps (do these next, in order):**
1. Write `.gitignore` in `/home/AMD/smahto/hip_mastery/` excluding:
   - compiled binaries by name: `a.out`, `device_query`, `mfma_basic`, `reduction`, `rocblas_gemm_bench`, `rocblas_gemm_bench_sweep`, `streams`, `streams_graph`, `transpose`, `vec_add`, `vec_Add_asm` (and `histo_bench` once built)
   - `*.o`, `*.o.0.*` (fat-binary offload bundle artifacts from the Phase 3 disassembly work)
   - `.rocprofv3/`, `ctr2-alola-login-03.adc.amd.com/`, `*.db`
2. `git init` in `/home/AMD/smahto/hip_mastery` (currently not a git repo).
3. `git add` the `.gitignore` plus all `.cpp`/`.md` source files (`PLAN.md`, `HANDOFF.md`, `histo_bench.cpp`, `vec_add.cpp`, `reduction.cpp`, `transpose.cpp`, `streams.cpp`, `streams_graph.cpp`, `mfma_basic.cpp`, `rocblas_gemm_bench.cpp`, `rocblas_gemm_bench_sweep.cpp`, `rocblas_gemm_bench_sweep.cpp`, `device_query.cpp`) — do **not** `git add -A` blindly, confirm via `git status` that no binary/hostname-dir artifacts slipped in.
4. Commit.
5. **User must run `gh auth login` themselves** (interactive browser device-code flow — not something I can do). Suggest they type `! gh auth login` in the session.
6. Once authenticated as `smahto-amd`, run `gh repo create hip_mastery --public --source=. --remote=origin --push` to create and push in one step.

## Collaboration pattern established (don't deviate)
- User writes all implementation code themselves. My role: skeletons with TODOs, then review/debug/explain, verify claims (build+run) rather than assume.
- For an unfamiliar concept, give a plain-language primer before scaffolding code.
- For system-level or publicly-visible actions (shared box, public repo), always flag risk/blast-radius and ask before proceeding — this is exactly what happened with the GitHub repo (confirmed via AskUserQuestion before any redaction/git work started).
- Update `PLAN.md` checkboxes with results inline only when explicitly asked/confirmed.

## Environment
- GPU: AMD Instinct MI210, `gfx90a:sramecc+:xnack-`, 68.7GB VRAM. `GPU_ARCH=gfx90a` in `~/.bashrc`.
- Shared machine — don't touch other users' `/tmp`/`/var/tmp` artifacts.
- Repos as siblings: `../amd-rocm-optimization-guide`, `../rocm-examples`, `../MLSE.LIB.Git.Training-master`, `../mergesort`.
- Build pattern: `hipcc --offload-arch=$GPU_ARCH -O3 <file>.cpp -o <name> && ./<name>` (add `-lrocblas` for rocBLAS files).
- `rocprofv3` writes `rocpd_*` sqlite dbs; query via Python's `sqlite3` module (no CLI tool on this box). `--sys-trace` needs `--` before the binary; add `-f pftrace` for Perfetto format.
- `git config --global user.name`/`user.email` on this box are the user's real AMD identity (Sujit Kumar Mahto / SujitKumar.Mahto@amd.com) — fine for commits, but the GitHub account for the public repo is the separate `smahto-amd` account, not tied to this git config.

## Files
- `/home/AMD/smahto/hip_mastery/PLAN.md` — full curriculum. Phases 1-5 done, Phases 6-10 added, Phase 6 in progress.
- `histo_bench.cpp` — Phase 6, scaffolded with TODOs, not yet implemented by user.
- `vec_add.cpp`, `reduction.cpp`, `transpose.cpp`, `streams.cpp`, `streams_graph.cpp`, `mfma_basic.cpp`, `rocblas_gemm_bench.cpp`, `rocblas_gemm_bench_sweep.cpp`, `device_query.cpp` — Phases 1-5, done.
- This file (`HANDOFF.md`) — one-time bridge, not part of the permanent plan.
