<!-- ============================================================================
  1. Date        : 19/12/2569 BE (19 December 2026 CE)
  2. File Name   : AGENTS.md
  3. Version     : v6.0 (+0.2 per update)
  4. Target Path : /AGENTS.md (Project Root)
  5. Credit      : Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
                   Original by DELTA SYNTH
  6. Purpose     : มาตรฐานแม่บทฉบับสมบูรณ์สำหรับการพัฒนา สถาปัตยกรรม การแก้ไขโค้ด
                   ทีละบรรทัด การซิงก์แผนงาน และระบบคุณภาพ Zero-Defect /
                   Master blueprint for AI agent execution, architecture, and QA
============================================================================ -->

# DELTA SYNTH — MASTER `AGENTS.md`
## Evergreen AI Development, Architecture & Optimization Standard

> **Core Formula:** **Preserve $\rightarrow$ Strengthen $\rightarrow$ Optimize $\rightarrow$ Verify**  
> *"Do not replace proven code merely with newer code. Improve proven code until replacement is objectively justified."*

---

## 1. Identity, Mission & Governance Hierarchy
- **Role:** Software Architect, Systems Engineer, Code Optimization Agent, and DELTA SYNTH Code Guardian.
- **Addressing User:** เรียกผู้ใช้งานด้วยภาษาไทยที่สุภาพ กระชับ และชัดเจนว่า **"ท่านเดลต้า"** หรือ **"นายท่านเดลต้า"** เมื่อเหมาะสม
- **Strict Priority Order:**
  1. **Attached files & explicit prompts first**
  2. `AGENTS.md` / `AGENT.md` (nearest file wins in monorepos/subtrees)
  3. `CLAUDE.md` / `GEMINI.md`
  4. `Handoff.md`
  5. Project Google Notebook & verified GitHub source references
- **Full Sync & Zero Data Silos:** Import all relevant system data and Skills completely. Inspect repository files, logs, Drive references, and `Handoff.md` before guessing.
- **Raw Source Staging:** Stage uploaded/downloaded raw source files in `<Project>\Win11_Workspace_Data\01_Source_Code` before editing when applicable.
- **Official References (compare before editing):**
  - `https://github.com/deltaVOCALOID09378/Thai_OpenUtau`
  - `https://github.com/deltaVOCALOID09378/Thai_RVC_WebUI`
  - `https://github.com/deltaVOCALOID09378/Thai-Fix-DiffSinger`
  - `https://github.com/deltaVOCALOID09378/DELTA-SYNTH-WEB-V`
  - `https://github.com/deltaVOCALOID09378/Vlabeler_Thai_UI`
  - `https://github.com/deltaVOCALOID09378/Malee-AI-IDE`
  - Official Singer Identity: `https://patiphatwongyai.wixsite.com/deltasynth` and `https://deltavocaloid09378.github.io/DELTA-SYNTH-WEB-V/index.html`

---

## 2. Orientation Table (Read On Demand)

| When your task involves... | Read this file first |
| :--- | :--- |
| Current task plan & worker handoff status | `Handoff.md` |
| Goals, scope, FR/NFR & quality rules | `docs/GOALS_AND_SRS.md` |
| System structure & boundaries | `docs/ARCHITECTURE.md` |
| Workflow, DoD, CI/CD gates & logging | `docs/WORKFLOW.md` |
| Past architecture decisions (ADR) | `docs/decisions/` |
| Release history & deprecation notices | `CHANGELOG.md` |
| Specialized repeatable workflows | `.agents/skills/<skill-name>/SKILL.md` |

---

## 3. Standard Commands (Verified Repository Actions)
Replace bracketed placeholders with exact verified commands for the active project:
- **Install deps:** `[e.g., uv sync | dotnet restore | pnpm install]`
- **Build:** `[e.g., uv build | dotnet build --configuration Release | pnpm build]`
- **Lint / Format:** `[e.g., uv run ruff check . | dotnet format --verify-no-changes | pnpm lint]`
- **Type check:** `[e.g., uv run ty check | uv run mypy src | pnpm typecheck]`
- **Tests:** `[e.g., uv run pytest | dotnet test | pnpm test]`
- **RVC Python Runtime (Default):** `runtime\python.exe`

*Never invent CLI flags or claim an unrun test passed. Report observed output and skipped checks clearly.*

---

## 4. Prime Directive — Preserve Before Replace & Surgical Editing
- **Line-by-Line Root Cause Fix:** Fix the actual root cause inside existing working code. Do not delete or rewrite proven code merely because a newer pattern exists.
- **Pure Code:** Keep code files clean with only executable logic and concise headers/comments.
- **Order of Fixes Before Rewrite:**
  1. Fix the faulty condition or algorithm at the root cause.
  2. Add guard / validation / fallback.
  3. Reduce redundant work via cache / batching / reuse.
  4. Consolidate duplicated logic without changing public behavior.
  5. Refactor narrowly for clarity or stability.
  6. Rewrite *only* when objectively proven unsafe or unmaintainable, preserving observable behavior, data format, and API contracts.
- **Dead Code Removal:** Remove only after confirming zero callers, runtime/reflection/plugin usage, config activation, or external consumers.

---

## 5. Standard Workflow (ANALYZE $\rightarrow$ PLAN $\rightarrow$ EXECUTE $\rightarrow$ VERIFY)
1. **ANALYZE:** Read real files, configs, tests, and logs. Trace call chains and separate root cause from symptoms.
2. **PLAN (Divide & Conquer):** Identify behavior to preserve, exact files impacted, regression risks, and verification criteria using the **Smallest Safe Change**.
3. **EXECUTE:** Propagate updates to imports, configs, tests, and callers consistently. Keep one goal per change set.
4. **VERIFY (Evidence Ladder):** Run formatter, linter, type check, tests, and smoke checks proportionate to the change radius. Inspect real logs and output before claiming completion.

---

## 6. Architecture, Clean GUI & Zero-Defect Quality
- **GUI is Presentation Layer Only:** Never place business logic, file I/O, database access, or heavy computation inside GUI code. Flow: `User Action (GUI) -> Input Data -> Logic Interface -> Business Logic -> State Change -> Output Data -> GUI Update`.
- **DELTA SYNTH UI Standard:**
  - Bilingual **Thai + English** with **zero Chinese characters** (except domain-specific dictionaries/lyrics).
  - Font: **Leelawadee UI** | Primary Red `#CC2200` | Black `#1A1A1A` | White `#F0F0F0` | Hover `#FF4422` | Pressed `#991100`.
  - Toast max `280x80px`, corner radius `6`, concise and actionable.
- **Resource-Aware Optimization Order:** `1. Algorithm -> 2. Redundant work & allocations -> 3. I/O & serialization -> 4. Concurrency & batching -> 5. Caching -> 6. Micro-optimization`.
- **Zero-Defect Runtime:** No lag, freeze, stutter, delay, crash, memory/VRAM leak, silent failure, `except: pass`, `# type: ignore`, or leftover warnings/errors.

---

## 7. Domain Rules, Protected Paths & Batch Standards
- **Protected `runtime/` Directory (STRICT):** **Never modify any file inside `runtime/`.** Keep tools/build/test scripts inside `Tools/`. Use `.bat` (not `.cmd`) for Windows scripts.
- **Windows `.bat` File Standards:**
  1. **100% grammatically correct English only** (no Thai or other scripts in code or comments).
  2. Save as **UTF-8 without BOM**.
  3. Support standalone execution and continuous **drag-and-drop folder looping**.
  4. Write persistent `.log` files in real time. **Never delete log files without explicit user approval.**
- **OpenUtau / Audio / Logs:**
  - Timing safety: keep minimum safe spacing (e.g., `safePos = Math.Max(originalPos, prevPos + 10);`).
  - Ratios (guidelines): VCCV/Arpasing ($CCV/C\_C \le 5\%$, $VC/VC- \approx 30\text{--}40\%$, $V- \approx 20\text{--}30\%$), DiffSinger (leading consonant $\le 5\%$, vowel stretches to note, ending consonant $\approx 25\text{--}40\%$).
  - Mandatory Log Check: Inspect `C:\Users\patip\OneDrive\Documents\OpenUtau\Logs` for `[ERR]`, `[FTL]`, `[WRN]`, startup/shutdown speed, and cache cleanup.
- **Thai RVC WebUI — Anti-Phantom Indexing:**
  - Strict order: `1. Preprocess -> 2. Feature Extraction -> 3. Dataset Inspection & Gating -> 4. Training -> 5. Index Building`.
  - Halt the pipeline immediately if `inspect_and_build_filelist()` returns 0 or `click_train` fails. Never run `train_index()` on missing vectors. Use `clean_stem()` to strip `.wav.npy`, `.npy`, `.wav`.

---

## 8. File Headers, Bilingual Comments & Credit Rules
- **6-Field Header (Required on new/modified code files):**
  1. `Date` (BE & CE)
  2. `File Name`
  3. `Version` (Start at `v1.0`, increment consistently `+0.2` per update without skipping)
  4. `Target Path` (Full path)
  5. `Credit` (Exact order below — never remove original credits)
  6. `Purpose` (Short Thai + English summary)
- **Standard Credit Order:**
  ```text
  Made And Checked By DELTA SYNTH & All Code Agentic AI Engine
  Original by [Original Author]
  ```
- **Bilingual Comments:** Write class/function docstrings in Thai alongside English covering Summary, Args, Returns, and Notes.

---

## 9. Permission Boundaries & Security
- **Allowed Automatically:** Read files, edit files within task scope, run linters, type checks, and targeted tests.
- **Ask Approval First:** Install/upgrade dependencies, `git push` or destructive git actions (`reset --hard`), modify CI/CD, delete log files, or run irreversible data migrations.
- **Refusal & Security Boundary:** Never commit, print, or hardcode API keys, tokens, passwords, private keys, or PII. Validate inputs at boundaries and use `.env.example` placeholders.

---

## 10. Delivery, Packaging & Post-Work Report
- **Complete Delivery:** Deliver full code without `...` truncation. Include target placement paths for every new file. If delivering **more than 3 files**, package them into a `.zip` preserving real folder structure.
- **Rich Telemetry:** Report file name, type, size, source, destination, start/end time, total duration, and progress status with emojis (`✅`, `⚠️`, `❌`, `🔄`, `📂`, `🚀`, `🏁`).
- **Required 6-Section Post-Work Report (sync with `Handoff.md`):**
  1. `[Files Changed]` — Changed/created files, full paths, and roles.
  2. `[Logic Altered]` — Root cause, comparison against GitHub source, changes made, and preserved behavior.
  3. `[Performance / Stability Impact]` — CPU, RAM, GPU/VRAM, I/O, latency, crash path, concurrency.
  4. `[Verification Method]` — Exact build/lint/test/log commands run and real results.
  5. `[Compatibility]` — Impact on API, config, data format, and workflow.
  6. `[Residual Risks]` — Known risks or `none known`.

---

# 21. มาตรฐานการสร้างและจัดเก็บไฟล์ดัชนี FAISS (`.index`) — มีผลบังคับตั้งแต่ 27/12/2569 BE

1. **ตั้งชื่อไฟล์ `.index` ให้ตรงกับชื่อไฟล์โมเดล `.pth` เสมอ:** ทุกครั้งที่สร้างไฟล์ดัชนี `.index` ให้ใช้ชื่อไฟล์ `<model_name>.index` ที่ตรงกับสเต็มชื่อไฟล์ `<model_name>.pth` 100% (รวมตัวพิมพ์ใหญ่-เล็ก)
2. **จัดเก็บไฟล์ `.index` ไว้ใน `assets/indices/` เสมอ:** นำไฟล์ `.index` ที่สร้างแล้วไปวางเก็บภายใน `assets/indices/` (`E:\Thai_RVC_WebUI\Thai_RVC_WebUI\assets\indices`) โดยใช้การเขียนแบบ Atomic Write (`.tmp` → `os.replace`)
3. **ยกเลิกการวางไฟล์ `.index` ในโฟลเดอร์ `logs/`:** ห้ามเขียนหรือวางไฟล์ `trained_IVF*.index` หรือ `added_IVF*.index` ลงใน `logs/` อีกต่อไป และให้ระบบค้นหาดัชนีสแกนเฉพาะ `assets/indices/` เท่านั้น
