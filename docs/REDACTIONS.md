# Redactions and history rewrite

This repository was prepared for publication by rewriting its local Git history once, before it
was first pushed. No numerical measurement, configuration or conclusion was changed.

## What changed

1. **Machine-specific paths.** Seven run-generated result files recorded absolute file-system
   paths of the original workstation. Two path prefixes were replaced throughout the history:
   * the absolute path of the local working copy of this repository, replaced by `<repo>`;
   * the absolute path of the user's virtual-environment directory, replaced by `~/.virtualenvs`.

   Each file contains exactly one such occurrence. The remainder of every affected path (relative to
   the repository or to the environment directory) is unchanged.
2. **Commit identity.** The author and committer e-mail address of every commit was replaced by the
   author's GitHub no-reply address. Author names and original commit dates are preserved.
3. **Private material removed from history.** Material prepared privately alongside the project
   (a presentation and two administrative documents) was removed from every commit. A cleaned
   `docs/STATUS.md` with the scientific run log was added afterwards.

The original, unredacted history and files are retained privately by the author.

## Redacted result files

| File | Field | Occurrences | SHA-256 before | SHA-256 after |
|---|---|---|---|---|
| `results/m4B_ext700k/train.log` | log line 2: source checkpoint of the extension ("extending ... from stage 2 it 600000 to 700000") | 1 | `2c32ba089f08e45d1de19220f454946bcd2e6408a4076b716ed0567a401a386c` | `4a74c17774136bc4d75b4ea205adec6da9b5ab2180de5f81d9769d8a053a69b3` |
| `results/m4B_ext800k/train.log` | log line 2: source checkpoint of the extension ("extending ... from stage 2 it 700000 to 800000") | 1 | `395a18443426bd6f4f736b75f3d61798ffbab6bf315de6de1d4a43c5936ed847` | `9c09660c95e1b5e9cdab2977e23086cbc9be7a1712294050dce8604f40590c30` |
| `results/validation/checkpoint/recovery_report_m4.json` | `extension_250_to_400.log[0]`: scratch checkpoint of the extension recovery test | 1 | `b05d5b121526670c7ae62dc947e03b9e1a8749c2bde58cdf2c7f7b5b5fe96664` | `af6d0dddb2906b13337245db1130fa9c889841ddcf6b5ea34d3a12eab118edd9` |
| `results/validation/identifiability/env_equivalence_new_venv.json` | `prefix`: location of the isolated virtual environment | 1 | `8ea55762d03f4cd32114ec0272c8791339b4c31788d4e87238fe7ca85c53bd5f` | `9d19300918a06e66183ed0f6430f517075c8a11c5684f7d96560a4b03b5489ea` |
| `results/validation/identifiability/env_equivalence_old_venv.json` | `prefix`: location of the original project-local virtual environment | 1 | `516333eb5b87081c4c610ddacaa842507fe83c76bec022787e9e427ec647a1cf` | `530d4f23617f99c27953615b43d6d90535918d4202960671f8c4b9d763861011` |
| `results/validation/identifiability/profiles/profile_quick.json` | `start_sbinn_from`: checkpoint used as the SBINN starting point | 1 | `e7c8cff305c52d0a0191f147a137a553034a940382e80382a4ff53d1a01a6f7d` | `c2bf03e93996d5e9626922886f3c01aac2a81e90e4586977295f3881117721c9` |
| `results/validation/identifiability/profiles/profiles.json` | `start_sbinn_from`: checkpoint used as the SBINN starting point | 1 | `a3ad0327647eede3bb235832fdfc40b941e7e396f8be1327d24a0ad4bc093faf` | `9c2d77542fb186eaaebf18e734df19db36a2134d8e34493ab5ffca7ccbc9a7bd` |

## Verification

* Applying only the two substitutions to each original file reproduces the redacted file byte for
  byte; the JSON files remain valid JSON.
* The other 180 files in `results/` are byte-identical to the originals.
* No numerical value, metric, parameter estimate, log value or figure was altered. The paths are
  provenance metadata only.
* `results/SHA256SUMS` lists the SHA-256 of every published result file after redaction:
  `shasum -a 256 -c results/SHA256SUMS` (run from the repository root).

## Commit hashes

Commit hashes quoted in `docs/audit/` and in `results/` refer to the original local history:

| Original | Rewritten | Commit |
|---|---|---|
| `cb047fc` | `ea897bc` | SBINN for the ultradian glucose-insulin model: model, network, training, tests |
| `8babcb8` | `daf19e9` | Milestones 1-4: audit, forward validation, inverse reproduction, identifiability |
| `75b1524` | (removed) | contained only the private material listed above |
