---
paths:
  - "dev/ROADMAP.md"
  - "dev/roadmap_detalle/**"
---

# Roadmap

`dev/ROADMAP.md` is the single living roadmap of the project, written in Spanish. Agents write most of it, but a person reviews it and decides: every change must be readable and checkable by someone who was not in the session. Its section "Cómo se usa" holds the full rules; read it before editing the file. The rules that get broken most often:

- **A row is an index entry.** The cells "Qué" and "Estado" add up to 400 characters at most. Never append findings, measurements or session notes to a row.
- **Details go to `dev/roadmap_detalle/<ID>.md`**, linked from the "Detalle" cell. The file starts with "Estado vigente" (a short list of what holds today: what is left, what was measured, what is unchecked) and continues with the record of earlier text.
- **Write in the present**, in the row and in "Estado vigente": when a measurement, a priority or the scope changes, rewrite the sentence instead of adding another one after it. History lives in git (`git log -p -- dev/ROADMAP.md`).
- **A finished item leaves its row**: it moves to section 13 with its pull request number, and the same pull request deletes its detail file.
- **Priorities, scope and discards are proposals** (written as "propuesta, por valorar") until the user accepts them.
- **Keep changes reviewable**: complete sentences, no term that only makes sense inside a session, and say whether a text was moved unchanged or rewritten. Do not mix a batch of moved or rewritten rows with other roadmap changes.

To list the rows over the limit:

```bash
python -c "
head = []
for ln in open('dev/ROADMAP.md', encoding='utf-8'):
    c = [x.strip() for x in ln.strip().strip('|').split('|')]
    if ln.startswith('| ID |'):
        head = c
    elif not ln.startswith('|'):
        head = []
    elif 'Estado' in head and len(c) == len(head) and c[0] != '---':
        n = len(c[1]) + len(c[head.index('Estado')])
        if n > 400:
            print(n, c[0])
"
```
