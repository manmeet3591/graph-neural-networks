# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Is

Teaching materials for Graph Neural Networks (GNNs → MeshGraphNet → GraphCast). Each session is a directory with markdown explainers (Jay Alammar style) and Colab-ready Jupyter notebooks.

## Structure

- `session_XX_<topic>/` — each session is self-contained
- Markdown files (`01_`, `03_`, `05_`) are conceptual explainers with ASCII diagrams
- Notebooks (`02_`, `04_`, `06_`) are hands-on Colab notebooks
- Files are numbered to match the teaching order

## Conventions

### Markdown Style (Jay Alammar)
- ASCII art diagrams over images where possible
- Intuition and analogies before equations
- "Key Takeaway" boxes at the end of major sections
- No emojis

### Notebook Conventions
- First cell: `!pip install` with all deps
- Title markdown cell immediately after
- Markdown cells between code cells explaining what comes next
- Code cells under 30 lines, well-commented
- Must be runnable top-to-bottom in Google Colab

### Adding a New Session
1. Create `session_XX_<topic>/` directory
2. Add `00_session_plan.md` with timing and learning objectives
3. Alternate markdown explainers (odd numbers) and notebooks (even numbers)
4. Add `session_summary.md` at the end
5. Update `README.md` session table

## Frameworks
- **PyG** (`torch-geometric`): all GNN fundamentals and custom models
- **PhysicsNeMo** (`nvidia-physicsnemo`): production MeshGraphNet and GraphCast
