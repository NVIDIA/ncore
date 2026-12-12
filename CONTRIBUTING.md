# How to Contribute

We'd love to receive your patches and contributions to NCore. These guidelines are intended to help you get your contribution accepted as quickly as possible.

## Development Setup

### Install System Packages

In addition to nvidia drivers / cuda runtime (>11.1), the following system packages should be installed to build all parts of the project:

```bash
sudo apt-get install pandoc
```

### Setup GitHub Personal Access Token / Docker Credentials

Create a github personal access token with `read:packages` scope at [create-new-token](https://github.com/settings/tokens/new) and register the new token in `~/.netrc` file as

```netrc
machine maven.pkg.github.com
  login <GITHUB_USER>
  password <GITHUB_TOKEN>
```

by replacing `<GITHUB_USER>` with the user-name and `<GITHUB_TOKEN>` with the created token string.

[one-time operation]

### Cloning the Repository

```bash
git clone https://github.com/NVIDIA/ncore.git
```

### Install Bazel

The repository uses `bazel` as the core build-system (see `.bazelversion` for the required version).

The correct `bazel` version is most easily invoked using the official `bazelisk` wrapper.

`bazelisk` can be installed with one of the methods listed at [bazelisk-installation](https://github.com/bazelbuild/bazelisk#installation), or simply by running:

```bash
sudo wget -O /usr/local/bin/bazel https://github.com/bazelbuild/bazelisk/releases/latest/download/bazelisk-linux-amd64
sudo chmod +x /usr/local/bin/bazel
```

### Build and Test

```bash
# Build all targets
bazel build //...

# Run tests
bazel test //...
```

## Coding Guidelines

### Formatting

Format all code before submitting:

```bash
# Format all files
bazel run //:format

# Check for violations (used in CI)
bazel run //:format.check
```

This project uses:

- **Python**: Ruff (120 character line length)
- **Bazel files**: Buildifier

Note a special case for Bazel: the commands above are used both for traditional formatting and for linter warnings. Bazel attempts to fix some of the linter warnings automatically as part of the `//:format` target, but others will be left untouched and need to be manually corrected by the user.

For Python, in addition to `ruff format` and import sorting, the `//:format` and `//:format.check` targets run a `ruff check` lint pass using ruff's default rule set (pyflakes `F` plus the pycodestyle `E4`/`E7`/`E9` subsets). The rule selection and per-file ignores are configured under `[tool.ruff.lint]` in `pyproject.toml`. Auto-fixable violations (e.g. unused imports) are corrected by `//:format`; the rest are reported by `//:format.check` and must be fixed manually.

### Static Type Checking

All Python code is checked with `ty`, which runs automatically as a Bazel aspect during builds.

### License Headers

All source files must include SPDX license headers:

```python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
```

### Commit Messages

This project follows the [Conventional Commits](https://www.conventionalcommits.org/) specification. All commits must follow this format:

```text
<type>[optional (scope)]: <description>

[optional body]

[optional footer(s)]
```

With optional [breaking-change indicators](https://www.conventionalcommits.org/en/v1.0.0/#commit-message-with--to-draw-attention-to-breaking-change).

**Common types:**

- `feat`: A new feature
- `fix`: A bug fix
- `docs`: Documentation only changes
- `style`: Changes that do not affect the meaning of the code (formatting, etc.)
- `refactor`: A code change that neither fixes a bug nor adds a feature
- `perf`: A code change that improves performance
- `test`: Adding missing tests or correcting existing tests
- `build`: Changes that affect the build system or external dependencies
- `ci`: Changes to CI configuration files and scripts
- `chore`: Other changes that don't modify src or test files

Commit messages are validated in CI using [cocogitto](https://github.com/cocogitto/cocogitto) (`bazel run //:cog -- check` locally). PRs with non-compliant commits or merge commits will fail the conventional commits check.

## Code Reviews

All submissions, including submissions by project members, require review. We use GitHub pull requests from forks for this purpose. Consult [GitHub Help](https://help.github.com/articles/about-pull-requests/) for more information on using pull requests.

### Pull Requests

- Keep PRs as draft until you're ready for review
- Keep PRs focused and concise; address a _single_ atomic concern per PR
- If applicable, reference relevant issues that the PR is closing
- Ensure the CI passes with no warnings or errors, and that required approvals are obtained
- Ensure library versions are updated appropriately for changing public-facing APIs
- Include full test coverage for new or updated functionality
- Avoid committing commented-out code

### Linear History

This repository enforces a **linear commit history** of commits with conventional commit messages.

PRs are merged via **rebase only** (no merge commits).

Before submitting your PR, ensure your branch is _rebased_ on the latest `main` and is free of merge commits.

Once your PR is approved and its CI is green, it is merged by rebasing it onto the target branch.

### Agent Skills

Agent skills under `skills/` are published in the [NVIDIA/skills](https://github.com/NVIDIA/skills) catalog, which requires a signed validation result for every skill. A PR that changes anything under `skills/` therefore needs NVSkills validation before it can be merged: the required `nvskills / require-nvskills-ci` check stays red until it has passed. Other PRs pass this check immediately.

Validation is requested by a maintainer:

1. Comment `/nvskills-ci` on the PR. NVSkills CI validates the changed skills, which usually takes 10 to 20 minutes, and reports the result as the `NVSkills CI` status.
2. On success, it pushes a `chore(skills): attach NVSkills validation signatures` commit to the PR branch, adding the generated `BENCHMARK.md`, `skill-card.md` and `skill.oms.sig` files. Keep this commit as it is: do not squash, reword or re-sign it, and do not edit the generated files by hand, as that breaks the signature.
3. This commit is not GPG-signed, so CI does not start on it automatically. Comment `/ok to test <sha>` with its full SHA to run CI on it. It is the only exception to the [commit signature](#commit-signatures) requirement.

Any later change to a skill needs a new `/nvskills-ci` run.

For PRs from forks, the NVSkills signing account `svc-nvskills-signing` needs write access to the fork to push the signature commit, so add it as a collaborator on your fork.

## Releases & Versioning

NCore uses [Semantic Versioning](https://semver.org/) with versions determined automatically from [Conventional Commits](https://www.conventionalcommits.org/) via [cocogitto](https://docs.cocogitto.io/).

### Cocogitto Configuration

Cocogitto is configured via `.cog.toml` in the repository root. `bazel run //:cog -- <args>` runs the cocogitto
version used by CI in the workspace with this configuration. A locally installed `cog` works as well, but needs
`--config .cog.toml` (before the command) in all invocations:

```bash
bazel run //:cog -- check                   # Validate commit messages
bazel run //:cog -- bump --auto --dry-run   # Preview next version
```

### Branches

- `main` carries the next major version. New features, including breaking changes, target `main`.
- `release/<major>` (e.g. `release/19`) carries an earlier major version that still receives
  releases. It is branched from `main` before the first breaking change of the next major version
  lands. Bug fixes and non-breaking features for that version target the release branch.
- A fix that is needed in both lines lands on `main` first. It is then cherry-picked with
  `git cherry-pick -x` into a second PR against the release branch, adapted where the code has
  diverged.

Release branches follow the same rules as `main` (linear history, signed conventional commits,
required CI checks).

### Making a Release

The version of the `nvidia-ncore` wheel is the `embed_label` in `.bazelrc`. A release is a reviewed
PR with a single `chore(version): vX.Y.Z` commit that changes it, against `main` or the release
branch of that version. The body of that commit is the release notes.

```bash
# On an up-to-date branch based on the target branch
bazel run //:cog -- bump --auto   # or --patch / --minor / --major / --version X.Y.Z

# Write the release notes: add highlights, edit the drafted change list
git commit --amend -S --cleanup=scissors
```

`cog bump` computes the next version from the conventional commits since the previous release tag
reachable from the current branch, updates `.bazelrc`, and creates the release commit. It does not
create a tag. The commit body is drafted with the change list since that release tag (see
[Release Notes](#release-notes)).

When the release commit lands on `main` or a `release/*` branch, CI builds and publishes the wheel
to [PyPI](https://pypi.org/project/nvidia-ncore), then creates the `vX.Y.Z` tag on the release
commit and the [GitHub release](https://github.com/NVIDIA/ncore/releases). Pushes whose version
already has a tag do not release anything. If a release run fails, re-running it (or the CI run of
the next push to the same branch) completes the release.

### Pre-releases

Pre-releases use a SemVer pre-release version: alpha (`20.0.0-alpha.1`, APIs may still change),
beta (`20.0.0-beta.1`) and release candidates (`20.0.0-rc.1`), published to PyPI as `20.0.0a1`,
`20.0.0b1` and `20.0.0rc1` and marked as pre-releases on GitHub. Pass the version explicitly:

```bash
bazel run //:cog -- bump --version 20.0.0-rc.1
```

pip only installs pre-releases with `--pre` or an exact version pin.

### Release Notes

Release notes live on the GitHub releases only; the repository does not keep a changelog file. The
notes of a release are the markdown body of its release commit, so they are reviewed and can be
edited in the release PR. CI publishes the body as is, with two changes: wrapped lines are joined
(GitHub would otherwise show every line break), and links to the full diff since the previous final
release (and for pre-releases, to the diff since the previous pre-release) are appended.

`cog bump` drafts the body with the change list of the release: the commits since the previous final
release tag reachable from the release commit, grouped by commit type, with short commit ids and
authors (which GitHub links). Every release covers all changes since the previous final release,
including the changes of earlier pre-releases. Pre-releases following an earlier pre-release of the
same release list the changes since that one separately:

- alpha / beta: `### Changes since <previous pre-release>` first, followed by all changes of the
  release in a collapsed section
- release candidates: `### Changes since <previous final release>` first, followed by
  `### New since <previous pre-release>`

Typically, a `### Highlights` section is added above the change list, and entries are reworded or
dropped where the commit summaries are not helpful to users.

- Git removes lines starting with `#` from commit messages edited in an editor, which would remove
  the markdown headings. Use `--cleanup=scissors` (or `git config commit.cleanup scissors`) when
  editing the release commit.
- Authors are mentioned by GitHub username if they have an entry in `[[changelog.authors]]` in
  `.cog.toml`, and by name otherwise.

Preview the published notes of a release commit locally with:

```bash
bazel run //tools/release:release_notes -- publish <version> <release-commit>
```

Changes to the release notes tool (`tools/release/`) are tested by
`bazel test //tools/release:all`.

## Commit Signatures

We require that all commits are GPG-signed. This ensures commit authenticity and certifies your agreement with the Developer Certificate of Origin (DCO) below.

Any contribution which contains commits that are not signed will not be accepted. The only exception is the NVSkills signature commit described in [Agent Skills](#agent-skills).

### Setting Up GPG Signing

1. **Generate a GPG key** (if you don't have one):
   See [GitHub: Generating a new GPG key](https://docs.github.com/en/authentication/managing-commit-signature-verification/generating-a-new-gpg-key)

2. **Add your GPG key to your GitHub account**:
   See [GitHub: Adding a GPG key to your account](https://docs.github.com/en/authentication/managing-commit-signature-verification/adding-a-gpg-key-to-your-github-account)

3. **Configure Git to use your signing key**:

   ```bash
   # List your GPG keys to find your key ID
   gpg --list-secret-keys --keyid-format=long

   # Configure Git with your key ID
   git config --global user.signingkey <your-key-id>

   # Enable automatic signing for all commits (recommended)
   git config --global commit.gpgsign true
   ```

### Signing Commits

If you haven't enabled automatic signing, use the `-S` flag:

```bash
git commit -S -m "feat: add cool feature"
```

Your commits will show as "Verified" on GitHub once properly configured.

### Developer Certificate of Origin

By signing your commits, you certify your agreement with the following:

```text
Developer Certificate of Origin
Version 1.1

Copyright (C) 2004, 2006 The Linux Foundation and its contributors.
1 Letterman Drive
Suite D4700
San Francisco, CA, 94129

Everyone is permitted to copy and distribute verbatim copies of this
license document, but changing it is not allowed.
```

```text
Developer's Certificate of Origin 1.1

By making a contribution to this project, I certify that:

(a) The contribution was created in whole or in part by me and I have
    the right to submit it under the open source license indicated in the file; or

(b) The contribution is based upon previous work that, to the best of my knowledge,
    is covered under an appropriate open source license and I have the right under
    that license to submit that work with modifications, whether created in whole
    or in part by me, under the same open source license (unless I am permitted
    to submit under a different license), as indicated in the file; or

(c) The contribution was provided directly to me by some other person who
    certified (a), (b) or (c) and I have not modified it.

(d) I understand and agree that this project and the contribution are public and
    that a record of the contribution (including all personal information I submit
    with it, including my signature) is maintained indefinitely and may be
    redistributed consistent with this project or the open source license(s) involved.
```
