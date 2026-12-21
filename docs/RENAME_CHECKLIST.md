# Repository rename checklist

**Confirmed GitHub repository** · [Molinare226/synthetic-to-real-vision](https://github.com/Molinare226/synthetic-to-real-vision)

**Recommended description** · Research on few-shot subject-driven synthetic image generation for lightweight recognition and synthetic-to-real generalization, starting with seven-segment displays.

**Recommended topics** · `computer-vision`, `few-shot-learning`, `synthetic-data`, `synthetic-to-real`, `domain-generalization`, `diffusion-models`, `subject-driven-generation`, `lightweight-models`, `ocr`, `seven-segment-display`

## References audited

| Reference | Finding and disposition |
| --- | --- |
| Local checkout `seven-segment-dg-lab` | The old checkout label appeared in local-only session notes and recorded input paths. These are historical references. The host folder remains in place. |
| Git origin | `Molinare226/instrument-display-ocr` is the historical slug. `Molinare226/synthetic-to-real-vision` is the confirmed destination for `main`. |
| Historical `instrument-display-ocr` links | The archived README retains the original clone URL and directory name. Historical citations and reports retain their project context. |
| Active installation and links | The active README works from an editable checkout root without requiring a particular checkout name. The PaddleOCR usage example uses a neutral checkout path. Maintained documentation links use relative paths. |
| Package metadata | `pyproject.toml` describes the new research direction and adds discovery keywords. The distribution name `instrument-display-ocr`, version, dependencies, entry-point modules and `segment_ocr` import remain compatible with existing environments and callers. A package registry rename would be a separate decision. |
| CI | Git tracks no workflows. The local ignored `.github/modernize/` tooling is outside the release. GitHub-side Apps, branch rules, secrets and deployment configuration require maintainer review. |
| Historical archives and Git history | Existing logs, artefact paths, archives and commit identities preserve the original names and evidence. The archive index provides current navigation without rewriting the preserved README. |

## Before an approved rename

- [x] Update active research documentation and package description.
- [x] Preserve the original README and index the existing research evidence.
- [x] Audit origin, installation commands, tracked CI and name-bound links.
- [x] Confirm the GitHub owner, repository name and `main` branch.
- [ ] Review the documentation diff and approve the precise publication set. Check the [publication review](PUBLICATION_REVIEW.md) before adding further files.
- [ ] Inventory GitHub-side settings and any external clones, links, integrations or badges that use the old slug.

## After an approved rename

- [x] Repository rename and metadata handled by the owner in GitHub Settings.
- [ ] Update `origin` in active clones with `git remote set-url origin <new-clone-url>`, then confirm the fetch and push URLs. Update active external links and integration settings where needed.
- [ ] Verify clone, editable installation, test discovery and rendered links from a clean checkout of the renamed repository. Leave historical paths and report records in place.
