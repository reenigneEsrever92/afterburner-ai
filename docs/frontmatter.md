---
type: Reference
title: Front Matter
description: The YAML front matter schema used by concept documents in this bundle.
tags: [meta, okf]
status: draft
---

# Front Matter

Every concept document in this bundle starts with YAML front matter delimited
by `---` lines. The only required field is `type`; the rest are optional but
recommended.

## Fields

| Field         | Required | Description                                        |
| ------------- | -------- | -------------------------------------------------- |
| `type`        | yes      | The document kind, e.g. `Overview`, `Reference`.   |
| `title`       | no       | Human-readable title.                              |
| `description` | no       | One-line summary of the document.                  |
| `tags`        | no       | List of topics, e.g. `[rust, gpu]`.                |
| `status`      | no       | Lifecycle state, e.g. `draft` or `done`.           |

## Example

```yaml
---
type: Overview
title: Afterburner AI
description: A Rust framework for GPU-accelerated tensor operations.
tags: [rust, gpu, tensors]
status: draft
---
```

## Reserved filenames

`index.md` and `log.md` are reserved filenames and carry no front matter:

- `index.md` — navigation for a directory.
- `log.md` — the update log for the bundle.
