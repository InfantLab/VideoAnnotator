# Handover: getting the name `videoannotator` on PyPI

For a desktop agent that drafts messages in Caspar's email and browser. **Draft only: Caspar reviews and
sends each message himself.** Started 2026-12-18.

## The problem

VideoAnnotator 1.7.0 was released on 2026-12-18 (GitHub release `v1.7.0`, Zenodo
10.5281/zenodo.25384839, Docker image `ghcr.io/infantlab/videoannotator:1.7.0`). Its upload to
PyPI under the name `videoannotator` was refused:

> 400 The name 'videoannotator' is too similar to an existing project.

The existing project is **`video-annotator`**: https://pypi.org/project/video-annotator/

| | |
|---|---|
| What it is | "A Python package for video annotation, object tracking, and cropping" |
| Releases | 0.1.0 on 2024-12-09 and 0.1.1 on 2024-12-10; nothing since |
| Source | its PyPI page links to `github.com/jelimutaalidev/video-annotator`, which returns 404 (deleted). The GitHub account `jelimutaalidev` still exists. |
| Author | listed on the PyPI page as Moh. Jeli Almuta'ali, with an email address. Take the address from that page; don't guess one. |

PyPI blocks names that differ only by punctuation, so `videoannotator` can't be registered while
`video-annotator` exists. Nobody owns `videoannotator` itself.

Nothing is broken meanwhile. The launcher and Docker image don't use PyPI, and `pip install` works
from GitHub:
`pip install "videoannotator[all] @ git+https://github.com/InfantLab/VideoAnnotator@v1.7.0"`.

## What we want, best first

1. The author **deletes** `video-annotator` from PyPI (PyPI → Your projects → video-annotator →
   Settings → Delete project), so that we can register `videoannotator`. Or the author adds
   Caspar's PyPI account as an owner, so that we can delete it ourselves.
2. If the author doesn't reply, PyPI's administrators act under
   [PEP 541](https://peps.python.org/pep-0541/) (abandoned projects) to remove or transfer it, so
   that `videoannotator` can be registered.

We don't want to publish under `video-annotator` itself: our package, command and import are all
`videoannotator`.

## Draft 1: an email to the author

From Caspar's own email account, to the address on the PyPI page. Make it short, friendly, and
easy to say yes to:

- Who Caspar is: a developmental psychologist. VideoAnnotator is an open-source toolkit for
  annotating research video of infants and families (https://github.com/InfantLab/VideoAnnotator,
  MIT licence, with a Zenodo DOI and a paper in preparation).
- What happened: PyPI won't accept `videoannotator` because it is too close to their
  `video-annotator`.
- The ask: since `video-annotator` hasn't had a release since December 2024 and its GitHub
  repository is gone, would they be willing to delete it from PyPI, or add Caspar's PyPI account
  as an owner so we can handle it? Include the steps (PyPI → Your projects → video-annotator →
  Settings → Delete project; or Collaborators → Invite) so it takes them two minutes.
- If they still use it, say so and we'll look for another way. No pressure.
- Thanks, and Caspar's name and affiliation. Don't add a phone number or any other personal
  details beyond his usual signature.

Also draft a **second, shorter follow-up** to send if there is no answer in about three weeks.
PEP 541 asks for more than one attempt.

If the author has another public contact (a GitHub profile link, a website), note it for Caspar.
Don't contact them there.

## Draft 2: the PEP 541 request to PyPI

Send this only if the author hasn't answered **about six weeks after the first email**, or refuses
without a reason. It is a GitHub issue on https://github.com/pypi/support, using the **"PEP 541
Request"** issue template, filed from Caspar's GitHub account. Fill in the template with:

- **Project to be claimed**: `video-annotator`. Explain that we're asking for it to be removed (or
  transferred) so the similar name `videoannotator` can be registered. Ask for whichever the
  administrators prefer.
- **Your PyPI username**: Caspar's (ask him).
- **Reasons for the request**, from PEP 541's "abandoned project" rules:
  - no release since 2024-12-10;
  - the project's only listed source, its GitHub repository, has been deleted;
  - the author was emailed on the dates Caspar sent them, with no reply.
- **What we'd do with the name**: publish VideoAnnotator (1.7.0 released 2026-12-18; GitHub
  release, Zenodo DOI 10.5281/zenodo.25384839; a toolkit for research video of infants and
  families), whose distribution, import and command name are all `videoannotator`.
- Links: the refused upload's error text (above), the GitHub repository, the Zenodo record.

## Rules for the agent

- Draft only. Leave every message in Drafts (email) or unsubmitted (the GitHub issue) for Caspar.
- Use only facts from this page, or from the pages it links to as they are now. If something here
  is out of date (for example, the author's repository is back), say so instead of drafting around
  it.
- Put no personal information beyond Caspar's name, role, affiliation and his usual signature into
  any message.

## Report back

- Where each draft is and its full text.
- The dates to come back to: the follow-up (about three weeks after the first email) and the PEP 541
  request (about six weeks after).
- Anything you found that changes the plan.

## After the name is free

That part is for the coding agent, not the desktop agent:

1. Register the project. The first upload creates it, so re-run the publish job:
   `gh run rerun <run id> --job <build-and-publish job id>` on the v1.7.0 release run (50304943605;
   GitHub allows re-runs for 30 days), or publish 1.7.1.
2. Restore `pip install videoannotator[...]` in the docs and release notes.
3. Tick the PyPI note in `docs/development/roadmap_v1.7.0.md` and remove it from CLAUDE.md's Current
   Plan.
