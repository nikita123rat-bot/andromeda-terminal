# Andromeda Terminal

FX seasonality and COT positioning terminal, rebuilt every night by GitHub Actions and served by GitHub Pages.
No Claude involved: the workflow downloads the data, builds `index.html` and commits it.

## How it works

- `.github/workflows/refresh.yml` runs every night at 22:17 UTC (and on demand via **Actions → Refresh Andromeda Terminal → Run workflow**).
- `update.py` downloads Fed H.10 noon rates (federalreserve.gov), ECB reference rates, CFTC COT/TFF data and futures prices (Yahoo Finance), and writes `seasonality.html` from `template.html`.
- The current `index.html` is passed in as `previous.html`, so the COT Signals record of issued calls is continued and never recomputed. If a build would change an issued call, it stops with "COT Signals ledger check failed" and nothing is published.
- `check_page.py` checks the page before it is published. If anything fails, the site keeps the last good version and GitHub emails the repository owner.

## One-time setup

1. Create a new **public** repository on GitHub (e.g. `andromeda-terminal`). For a free GitHub account, Pages needs a public repository.
2. Upload all files from this folder, including the hidden `.github` folder, `.nojekyll` and `.gitignore`
   (drag and drop on "uploading an existing file", or `git push`).
3. **Settings → Actions → General → Workflow permissions:** choose "Read and write permissions" and save.
4. **Settings → Pages → Build and deployment:** Source "Deploy from a branch", branch `main`, folder `/ (root)`, save.
5. **Actions** tab: open "Refresh Andromeda Terminal" and click **Run workflow** once to test.

The terminal is then at `https://<your-user>.github.io/<repository>/`.

## Data sources

The page credits every source in its footer and in the "Quellen" panel.

| Source | Data | Link |
|---|---|---|
| Board of Governors of the Federal Reserve System (US), H.10 Foreign Exchange Rates | Daily noon buying rates in New York (main source) | https://www.federalreserve.gov/releases/h10/ |
| FRED, Federal Reserve Bank of St. Louis | Same H.10 series (DEXUSEU, DEXUSUK, DEXJPUS, DEXSZUS, DEXCAUS, DEXUSAL, DEXUSNZ), only if the Fed download fails | https://fred.stlouisfed.org |
| European Central Bank | Euro reference rates, for the days after the latest H.10 release | https://www.ecb.europa.eu |
| Bank of Canada | Legacy noon rates 2007–2017 (`bocleg.json`) | https://www.bankofcanada.ca/rates/exchange/ |
| U.S. Commodity Futures Trading Commission (CFTC) | Commitments of Traders: Legacy and Traders in Financial Futures reports | https://publicreporting.cftc.gov |
| Yahoo Finance | Daily prices of CME Group currency futures and the ICE Futures U.S. dollar index (COT Signals score only) | https://finance.yahoo.com |

The sources are not responsible for this tool. Nothing here is investment advice.

## Files

| File | Purpose |
|---|---|
| `index.html` | The published terminal (rewritten by every run) |
| `update.py` | Data download and page build |
| `cot_engine.py` | COT Signals model |
| `template.html` | Page template |
| `bocleg.json` | Bank of Canada legacy noon rates 2007–2017 (static gap fill) |
| `check_page.py` | Pre-publish check |
| `requirements.txt` | pandas, numpy |
