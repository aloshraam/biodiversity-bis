# BioSignal — Build Guide

A step-by-step walkthrough, written for someone who hasn't done this before.
Each step says what to do, then why you're doing it.

Work through it in order. Don't skip ahead — if step 3 fails, step 4 won't work
and you'll waste an afternoon trying to figure out why.

---

## Before you start: what you're actually building

Four things, in sequence:

1. A **database** that can store points on a map (PostGIS)
2. A **loader** that reads your GBIF file and puts it in the database
3. A **scorer** that works out, for each hexagon, how much you can trust its species count
4. An **analysis** that tests whether the score is any good

Steps 1 and 2 are plumbing. Step 3 is your contribution. Step 4 is your Chapter 4.

---

## Step 0 — Install the tools

You need four things installed.

**Docker Desktop** — from docker.com. This runs your database. You don't need to
understand Docker; you just need it running. Look for the whale icon in your
taskbar or menu bar.

*Why Docker?* Your database needs PostgreSQL with the PostGIS extension, at
specific versions, configured a particular way. Installing that by hand is
fiddly and different on every machine. Docker packages it so one command sets it
up identically anywhere — which is also how you satisfy the reproducibility
criterion in your dissertation. An examiner can run your project without
installing a database.

**Python 3.11 or newer** — from python.org. On the installer, tick *"Add Python
to PATH"*. If you miss that box, nothing else will work.

**Git** — from git-scm.com. Plus a free account at github.com.

**A code editor** — VS Code (code.visualstudio.com) is the usual choice.

Check everything installed:

```bash
docker --version
python --version
git --version
```

Three version numbers means you're ready. An error means that tool didn't
install properly — fix it before moving on.

---

## Step 1 — Set up the project folder and Git

Put the `biodiversity-bis` folder wherever you keep your work. Then, from
inside it:

```bash
git init
git add .
git commit -m "Initial project structure: Docker, schema, ETL skeleton"
```

Create an empty repository on github.com (no README, no .gitignore — you have
those). Then connect it:

```bash
git remote add origin https://github.com/YOUR-USERNAME/biodiversity-bis.git
git branch -M main
git push -u origin main
```

**Do this today, before writing any code.** Your marking criteria require a
"continuous version control history" as proof of your 30-credit workload. A
repository created two weeks before submission with four commits tells a story
you don't want told. From here on, commit whenever you finish something —
several times a week, with messages that describe what changed.

Then paste the repository URL into Appendix A of your dissertation.

---

## Step 2 — Create your .env file

Copy `.env.example` to a new file called exactly `.env`, and fill it in:

```
POSTGRES_USER=biosignal
POSTGRES_PASSWORD=pick_something
POSTGRES_DB=biodiversity
PGADMIN_EMAIL=you@example.com
PGADMIN_PASSWORD=pick_something_else
```

*Why a separate file?* Passwords shouldn't live in code you push to a public
repository. `.gitignore` already excludes `.env`, so your real passwords stay on
your machine while `.env.example` shows others what settings are needed. This is
standard practice and worth a sentence in Chapter 3.

---

## Step 3 — Start the database

```bash
docker compose up -d
```

Wait about fifteen seconds, then check:

```bash
docker compose ps
```

Both containers should say "running" or "healthy".

Now open **http://localhost:5050** in your browser. That's pgAdmin, a visual
interface to your database. Log in with the pgAdmin email and password from your
`.env`. Add a server: hostname `postgis`, port `5432`, and the Postgres username,
password and database name from `.env`.

You should see four empty tables: `species`, `habitats`, `grid_cells`,
`observations`.

*What just happened?* Docker downloaded a PostgreSQL image with PostGIS,
started it, and ran `database/init.sql` to create your tables. PostGIS is what
makes this a *spatial* database — it adds geometry columns and functions like
"how far is this point from that line", which you'll need for the road-proximity
indicator.

**If something goes wrong:** `docker compose down -v` wipes everything and lets
you start clean. The `-v` deletes the stored data too, so only use it when you
genuinely want a fresh start.

---

## Step 4 — Install the Python packages

```bash
pip install -r requirements.txt
```

If `pip` isn't recognised, try `python -m pip install -r requirements.txt`.

---

## Step 5 — Put your GBIF file in place

Move your downloaded GBIF file to `data/gbif_dublin.csv`.

If it has a different name, either rename it or edit `GBIF_CSV` in
`etl/config.py` to match.

Two things to check first. GBIF's "Simple CSV" is actually **tab-separated**
despite the extension — the loader handles this, but don't be confused if it
looks odd in Excel. And it usually arrives as a `.zip`, so extract it first.

Find out how big it is:

```bash
wc -l data/gbif_dublin.csv
```

Anywhere from 50,000 to 500,000 rows is normal for Dublin. Write the number
down — it goes in Appendix B.

---

## Step 6 — Load the data

```bash
python etl/step1_load_gbif.py
```

This prints a cleaning summary showing how many records were removed and why.
**Screenshot it or copy it into a file.** That table goes straight into your
appendix, and you can't reconstruct it later.

*What it's doing:* reading the file, discarding unusable records, working out
which hexagon each observation falls in, and writing three tables. The hexagon
assignment is the interesting part — H3 calculates the cell directly from the
coordinates, so it takes seconds rather than the minutes a geometric overlay
would need.

**Sanity check:** if it says fewer than a few thousand records survived, your
bounding box in `config.py` probably doesn't match the filters you used on the
GBIF website. Check them against each other.

Commit your progress:

```bash
git add . && git commit -m "Load and clean GBIF occurrence data"
```

---

## Step 7 — Fetch the road data

```bash
python etl/step2_fetch_roads.py
```

Takes about ten to thirty seconds.

*Why:* one of your four indicators measures how many observations sit right
beside a road. To compute that, you need the roads. This is your second dataset,
and it downloads itself.

Note it includes footpaths and cycleways, not just motor roads — a birdwatcher
on a park trail is showing exactly the access-driven behaviour you're trying to
detect.

Overpass is a free shared service and sometimes refuses when busy. The script
retries. If it keeps failing, wait ten minutes and run it again.

---

## Step 8 — Compute the scores

```bash
python etl/step3_indicators.py
```

This is the important one. It computes all four indicators, combines them into
the confidence score, and sorts every hexagon into Q1–Q4.

The road-proximity step is the slow part — it's asking the database, for every
observation, whether any road passes within 50 metres. On a large dataset this
can take several minutes. That's normal.

**The quadrant table it prints at the end is your first real result.** The Q2
percentage is the headline number of your entire dissertation: the proportion of
apparent biodiversity hotspots that are probably just well-walked places.

---

## Step 9 — Run the analysis

```bash
python analysis/step4_analysis.py
```

This is what Keith's email asked for, in five parts:

1. **Correlations between your four indicators** — are they measuring four
   different things, or is there redundancy? If two correlate above 0.7, say so
   openly in the dissertation. That's honesty, not failure.

2. **Alternative weightings** — does your conclusion survive if you weight the
   indicators differently? Your criterion S2 wants a Jaccard index of at least
   0.70.

3. **Ablation** — remove each indicator in turn. The ones whose removal changes
   the most are the ones doing real work.

4. **Baseline comparison** — the big one. Does your four-part score tell you
   anything that simply counting records doesn't? Keith singled this out, so
   spend time on it. You want broad agreement *with meaningful disagreements* —
   and those disagreeing hexagons are your worked examples.

5. **Permutation test** — is your Q2 proportion bigger than chance would
   produce?

Save the output. All of it goes into Chapter 4.

---

## Step 10 — Run the tests

```bash
pytest tests/ -v
```

For a coverage figure:

```bash
pip install pytest-cov
pytest tests/ --cov=etl --cov-report=term-missing
```

*Why bother?* Your criterion Q1 promises at least 70% coverage. More usefully,
writing these tests already found a real bug: the rarefaction slope calculation
had an off-by-one error that made fully under-sampled hexagons score 0.91
instead of 1.0. That would have skewed every confidence score in the study, and
you'd never have spotted it by looking at the map.

Write that up in Section 3.11 (Development Issues and Fixes). Examiners want
evidence your tests actually do something.

---

## After that

Once these steps run cleanly you have the core of the dissertation. What
remains:

- **The API and web map** (Chapters 3.9–3.10) — makes it demonstrable
- **Usability testing** (Chapter 4.8) — eight people, ten questions, one afternoon
- **Writing Chapters 3, 4 and 5** — as you go, not at the end

---

## When something breaks

**"No module named ..."** — you missed step 4, or you're using a different
Python than the one where you installed packages.

**"Connection refused"** — the database isn't running. `docker compose up -d`.

**"relation does not exist"** — the tables weren't created. `docker compose down -v`
then `docker compose up -d` to rebuild from `init.sql`.

**Almost every record removed during cleaning** — bounding box mismatch. Compare
`config.py` against your GBIF download filters.

**Road proximity takes forever** — normal on a big dataset. If it's over ten
minutes, check the spatial index exists: in pgAdmin, run
`SELECT indexname FROM pg_indexes WHERE tablename = 'habitats';` and confirm you
see `idx_habitats_geom`.

Whatever goes wrong, write it down. Section 3.11 of your dissertation is
literally a record of problems encountered and how you solved them, and it's
much easier to write if you keep notes as you go.
