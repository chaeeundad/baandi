# Contributing to BAANDI

BAANDI is an open computational materials science engine developed in public
with a research community. Issues and pull requests are on GitHub. Technical
rules (read order, ownership, tickets, verification gates) are in
[AGENTS.md](AGENTS.md) and [docs/INDEX.md](docs/INDEX.md); every contribution
must pass `scripts/check.sh` and keep the validation evidence honest.

## License of contributions

- BAANDI is licensed under the GNU General Public License, version 3 or any
  later version (GPL-3.0-or-later); see [LICENSE](LICENSE) and
  [NOTICE](NOTICE). By contributing you license your contribution under
  GPL-3.0-or-later.
- You keep the copyright in your contribution. There is no copyright
  assignment and no Contributor License Agreement.
- You grant no exclusive right and no right to relicense your contribution
  under other terms to anyone, including the project operator, Virtual Lab
  (버추얼랩). The operator is bound by the same GPL terms as everyone else.
  BAANDI has no proprietary or commercial license and no dual licensing.
- Commercial use is permitted under the terms of the GPL, as is academic use.
- Versions up to commit `6283525e` were released under the MIT License and
  remain available under it ([LICENSES/README.md](LICENSES/README.md)). That
  does not apply to new contributions.

## Developer Certificate of Origin (DCO)

New contributions are submitted under the Developer Certificate of Origin 1.1.
Certify it by adding a `Signed-off-by` line with your real name and e-mail to
each commit:

```sh
git commit -s -m "Describe the contribution"
```

which appends `Signed-off-by: Your Name <you@example.org>` to the message.
The sign-off means you certify the following text, reproduced verbatim from
<https://developercertificate.org/>:

```text
Developer Certificate of Origin
Version 1.1

Copyright (C) 2004, 2006 The Linux Foundation and its contributors.

Everyone is permitted to copy and distribute verbatim copies of this
license document, but changing it is not allowed.


Developer's Certificate of Origin 1.1

By making a contribution to this project, I certify that:

(a) The contribution was created in whole or in part by me and I
    have the right to submit it under the open source license
    indicated in the file; or

(b) The contribution is based upon previous work that, to the best
    of my knowledge, is covered under an appropriate open source
    license and I have the right under that license to submit that
    work with modifications, whether created in whole or in part
    by me, under the same open source license (unless I am
    permitted to submit under a different license), as indicated
    in the file; or

(c) The contribution was provided directly to me by some other
    person who certified (a), (b) or (c) and I have not modified
    it.

(d) I understand and agree that this project and the contribution
    are public and that a record of the contribution (including all
    personal information I submit with it, including my sign-off) is
    maintained indefinitely and may be redistributed consistent with
    this project or the open source license(s) involved.
```

- The DCO applies to new contributions only. The existing Git history is not
  rewritten and earlier commits are not signed off retroactively.
- Automatic DCO checking on pull requests will be introduced later, after its
  compatibility with the agent and CI workflow of this repository has been
  checked. Until then, maintainers check sign-offs during review.
- A sign-off is a personal statement. Nobody, human or AI agent, may add a
  `Signed-off-by` line for another person without that person's explicit
  authorization.
- Commits written by the project's AI development agents carry no
  `Signed-off-by` line (owner decision, 2026-11-30). They reach `main` only
  through a pull request that only the project owner merges (owner decision,
  2026-11-30: agents open pull requests and report checks but never merge);
  that merge is the owner's acceptance of the change. When automatic DCO checking is
  introduced, these agent identities are exempted and listed with the check.

## Third-party code and external research

- State the source and the license of any third-party code, data or text you
  bring in, keep its copyright and license notices, and make sure its license
  is compatible with GPL-3.0-or-later. Record new dependencies in
  [docs/dependencies.md](docs/dependencies.md).
- Never copy Quantum ESPRESSO source code (see the QE source study policy in
  [AGENTS.md](AGENTS.md)); this rule protects the independence of the
  validation evidence and is kept under GPL as well.
- Methods taken from papers, other codes' documentation or other external
  research are cited (reference, DOI or URL) in the code comment or document
  that uses them.
- Pseudopotential files are never committed; they keep their own licenses.

## AI-assisted contributions

AI tools may be used. The person who submits an AI-assisted contribution is
responsible for it as for their own work: for its provenance (that it does not
reproduce code or text they may not contribute), for its licensing under
GPL-3.0-or-later, and for its correctness, verified with the repository's own
tests and evidence rules. The DCO sign-off is given by that person, not by the
tool.

## Academic credit

Scientific credit is given by citation and acknowledgement: cite BAANDI and
the methods it implements in publications, and name contributors in the
acknowledgements of work that uses their contribution. The Git history is the
record of who contributed what.
