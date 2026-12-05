---
name: release
description: Prepare a hoomd-rs release.
disable-model-invocation: true
---

You are going to help the user make a new tagged hoomd-rs release. Execute the steps in
order. If a step fails, work with the user to resolve the failure before continuing to
the next step. The release spans several pauses (possibly across sessions); when
resuming, determine which phase you are in from the git state before continuing.

hoomd-rs uses semantic versioning. Tags are `<major>.<minor>.<patch>` (there is no
prepended v).

## Before you start

Check that all crates are listed in all necessary files. The source of truth is Cargo.
The published crates are the workspace packages that do not set `publish = false`:

    cargo metadata --no-deps --format-version 1 \
      | jq -r '.packages[] | select(.publish != []) | .name' | sort

Every crate in that list must appear in each of these:

- `Cargo.toml`: `default-members` (except `hoomd-bevy`), and `[workspace.dependencies]`
  for every crate that another workspace crate depends on (`version = "X.Y.Z", path`
  entries, so `bump-my-version` updates them).
- `.bumpversion.toml`: one `hoomd-<crate>/README.md` entry per crate.
- `build_api_documentation.sh` and `diff_public_api.sh`: the `for package in` lists.
- `.github/workflows/release.yaml`: the `cargo publish -p` list (except crates that have
  yet to be published on crates.io).
- `doc/src/api/index.md`: one link per crate, sorted alphabetically.

The build_api_documentation, diff_public_api, and release lists must be in the same
order, and each crate must come after its `hoomd-*` dependencies (from the
`dependencies` field of `cargo metadata`).

Report any crate that is missing from a list, any list entry that is not a published
crate, and any ordering violation. All files must have the correct list before starting
the release process.

## Phase 1: Prepare the release branch

1. Run `git fetch origin`, then check the working directory. Stop if:
   - there are uncommitted changes (except for changes in `.claude/skills/release/`),
   - the current branch is not `trunk`, or
   - `git status -sb` shows `trunk` is ahead of or behind `origin/trunk`.
2. Determine the release type. Review the "Next release" section in
   `doc/src/release-notes.md` and run `./diff_public_api.sh`:
   - *major*: any public API item removed or changed incompatibly.
   - *minor*: new public API or features (*Added:* entries), no breaking changes.
   - *patch*: only fixes and non-API changes.
3. Get the most recent release with `git describe --tags --abbrev=0` and increment it
   according to the release type to determine the new `<version>`.
4. Ask the user to confirm that `<version>` is correct.
5. Create the release branch: `git switch -c release-<version>`.
6. Update to the latest prek hooks: `prek autoupdate --freeze`.
7. Apply the latest prek hooks: `prek run --all-files`. prek exits non-zero when it
   auto-fixes files; run it a second time and treat only a second failure as a failure.
8. Check for duplicate committers. This lists authors who are new since the last release:
   `comm -13 <(git log $(git describe --tags --abbrev=0) --format="%aN <%aE>" | sort | uniq) <(git log --format="%aN <%aE>" | sort | uniq)`.
   Compare each new author against the existing authors
   (`git log --format="%aN <%aE>" | sort | uniq`). If a new entry is a different name or
   address for an existing person, add entries to `.mailmap` to resolve them to a
   single name and address.
9. Check for broken links in the documentation: `./check_links.sh`. If there are broken
   links, report them to the user and ask whether to fix them before continuing.
10. Bump the version numbers throughout the codebase: `bump-my-version bump <type>`
    (where `<type>` is patch, minor, or major). This also renames `## Next release` in
    `doc/src/release-notes.md` to `## <version> (<date>)`; do not rename it by hand.
11. Edit the new release section in `doc/src/release-notes.md`:
    - For minor and major releases, add a `*Highlights:*` paragraph at the top of the
      section summarizing the most important changes (see previous releases for style).
    - Remove empty subsections (e.g. `*Deprecated:*` with no entries).
12. Update dependencies in `Cargo.lock`: `cargo update`.
13. Quickly check that hoomd-rs compiles: `cargo check --quiet`.
14. Update the open source license statements in the documentation:
    `cargo bundle-licenses --format yaml --output THIRDPARTY.yaml`.

Pause here to let the user review your changes. Tell the user to commit the changes and
open a pull request.

## Phase 2: Merge the release pull request

15. Wait for the pull request checks to complete: `gh pr checks --watch --fail-fast`.
    All pull request checks must pass before continuing.
16. Ask the user to confirm that the branch looks OK to merge, tag, and push.
17. Merge the pull request: `gh pr merge --admin --delete-branch --merge`.
18. Switch to trunk and update: `git switch trunk` then `git pull --ff-only`.
19. Check that the current branch is `trunk` and that HEAD is the release merge commit:
    `git log -1 --format=%s` must show
    `Merge pull request #<N> from glotzerlab/release-<version>`.

## Phase 3: Tag and publish

20. Make the release tag: `git tag -a <version> -m "hoomd-rs <version>"`.
21. Push the release tag: `git push origin <version>` (there is no preceding v).

GitHub Actions will trigger on the tag, upload the release to crates.io, and create a
GitHub release.

22. Find the workflow run ID: `gh run list --workflow release --branch <version>`. The
    run may take a few minutes to appear; retry briefly if the list is empty.
23. Remind the user to approve the workflows.
24. Wait for it to complete: `gh run watch <ID> --interval 10 --exit-status`.
25. Check that the GitHub release posted correctly: `gh release view <version>`.
26. Check that all hoomd-rs crates are published at `<version>`: for each crate listed in
    `diff_public_api.sh` (`hoomd-<package>`), run `cargo info hoomd-<package> --quiet` in a
    temporary directory (otherwise it would read the version in `Cargo.toml`). The
    crates.io index can take a minute to update; retry before reporting a crate missing.

## Phase 4: Prepare the release notes template

27. Switch to a new branch: `git switch -c template-release-notes`.
28. Add this template to `doc/src/release-notes.md` directly below the `# Release Notes`
    heading, above the `<version>` section:
    ```
    ## Next release

    *Added:*

    *Changed:*

    *Deprecated:*

    *Removed:*

    *Fixed:*
    ```
29. Tell the user to commit the change and open the pull request.
