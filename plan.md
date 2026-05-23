# AGNI Project Plan

## Vision
AGNI is a terminal-native autonomous AI runtime with persistent memory, modular skills, multi-tool orchestration, and cinematic operator UX.

## Objectives
1. Build a fast, immersive terminal-first experience.
2. Implement persistent memory and recall.
3. Create a modular skill system and tool router.
4. Deliver a polished operator UX with observability.
5. Prepare the foundation for future multi-agent orchestration.

## Phase 1: Core Runtime
- Implement the TUI shell using Textual and Rich.
- Build core command palette and workflow navigation.
- Define runtime event bus and logging pipeline.
- Add startup and status pipeline UX.

## Phase 2: Memory & Persistence
- Add session, short-term, and long-term memory storage.
- Integrate SQLite-based structured storage.
- Define semantic recall and embedding pipeline.
- Create memory indicators and history reporting in the TUI.

## Phase 3: Skills & Tools
- Design reusable skill architecture.
- Add example skills: SEO, Research, Coding, Memory.
- Implement a tool router for shell, web, SEO, file, and search tools.
- Connect skill pipelines to observable execution events.

## Phase 4: Observability & UX
- Surface execution logs, stats, and trace events.
- Build sidebar panels for sessions, active skills, and memory.
- Add live response streaming and structured messaging.
- Refine dark terminal theme with obsidian + embers palette.

## Phase 5: CLI & Packaging
- Create `agni` CLI entrypoint.
- Add config support and `~/.agni/config.yaml`.
- Prepare packaging for PyPI and GitHub distribution.
- Document install/run instructions.

## Milestones
- M1: Working Textual terminal UI with command palette.
- M2: Persistent memory storage and recall basics.
- M3: Skill execution pipeline and tool routing.
- M4: Observable runtime events and premium terminal UX.
- M5: Initial release packaging and docs.

## Notes
- Keep the interface keyboard-first and operational.
- Focus on runtime architecture over simple chatbot behavior.
- Make every feature feel like part of a cohesive intelligent OS.
