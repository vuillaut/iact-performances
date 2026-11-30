# Contribute

This database is only as good as the people who check it. If you work on
Cherenkov telescopes, you know performance numbers we do not have, and you
may spot a value we got wrong. Both help.

You need a GitHub account. Pick what fits the time you have:

| You have | You can |
|---|---|
| 2 minutes | [Report a wrong value](https://github.com/vuillaut/iact-performances/issues/new?template=wrong-value.yml) |
| 5 minutes | [Suggest a source](https://github.com/vuillaut/iact-performances/issues/new?template=new-source.yml) we should add |
| an afternoon | [Add a source yourself](#add-a-source) with a pull request |
| some Python | [Improve the code or the docs](#improve-the-code-or-the-docs) |

## Report a wrong value

A value that does not match its publication, a wrong zenith range, a
sensitivity attached to the wrong Crab spectrum, a missing erratum: open a
[wrong-value issue](https://github.com/vuillaut/iact-performances/issues/new?template=wrong-value.yml).
Every source page on the website has a link that fills in the source for you.

Tell us the record, what the publication says (table or figure number, page),
and what the database says. We fix the extraction script, not the numbers by
hand, so the fix stays reproducible.

## Suggest a source

A paper, a proceedings or an IRF release with performance values we do not
have yet: open a
[new-source issue](https://github.com/vuillaut/iact-performances/issues/new?template=new-source.yml)
with its DOI or arXiv id. Say which tables or figures matter to you, and
whether it replaces an older result. Authors of the publication are welcome:
you know which numbers are the right ones.

## Add a source

Adding a source means writing an `extract.py` that reads the values from the
original file (a LaTeX table, a data release, a vector figure) and writes one
record per curve, with its conditions and provenance. Nobody types numbers by
hand.

1. Fork the repository and clone it. Install with `uv sync`.
2. Check the source is not already there:
   `grep -r "<doi or arxiv id>" sources/*/source.yaml`.
3. Create the source: `uv run iact-perf new <instrument>_<firstauthor><year>_<topic>`.
4. Follow the [ingestion procedure](AGENTS.md). It covers every step, from
   picking the extraction path to the checks to run before you open the pull
   request. It is written for humans and coding agents alike: if you use one,
   point it at that file.
5. Run `uv run iact-perf validate`, `uv run iact-perf reproduce <slug>` and
   `uv run pytest`, then open a pull request.

In the pull request, list what you extracted, what you left out and why, and
any value you set to `unknown`. As the contributor, you are responsible for
the values: the review checks your method, and you check the numbers.

## Improve the code or the docs

The library (`src/iact_perf/`), the extraction readers
(`src/iact_perf/extract/`), the website and the user guide (`docs/user/`) all
take pull requests. Open an issue first for anything larger than a fix, so we
agree on the approach before you write it.

```bash
uv sync --group docs
uv run pytest
uv run ruff format . && uv run ruff check .
uv run iact-perf site --serve     # preview the website at http://127.0.0.1:8000
```

The [design notes](docs/design.md) explain why the database works the way it
does. A schema change needs an issue first: old records must keep validating.

## Licence

By contributing, you agree that data you add is published under CC-BY-4.0 and
code under BSD-3-Clause.
