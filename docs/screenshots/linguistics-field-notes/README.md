# Field notes screenshots

Captured in Chromium against `uvicorn webui.app:app` with fake
`SUPABASE`, `QDRANT`, `OPENAI` and `ANTHROPIC` values (no database or paid
service was reached).

| File | What it shows |
|---|---|
| `before-1280.png` | The room before this change: the 12-week path, with no Field notes shelf. |
| `before-390.png` | The same path at mobile width. |
| `after-1280.png` | December 2026 Field notes: five cards, area links, questions, five-minute actions, provenance lines and the Tried it toggle. |
| `after-390.png` | The same shelf at 390 px; one column, no sideways scroll. The first card shows a Tried it state that survives a reload. |

Checks run in the browser at both widths: five cards render, the top-nav and
path links reach `#field-notes`, area links resolve to the matching area card,
paper and DOI links open in a new tab, the author list expands, the toggle
persists across reload, there are no console errors, and
`documentElement.scrollWidth` equals `clientWidth` (zero horizontal overflow).
