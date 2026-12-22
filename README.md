# SuPeR fit kinetics 1:1 · V1.0

**Developed by PhD students at Tsinghua University (THU) for surface plasmon resonance (SPR) analysis with Biacore Insight Evaluation exports.**

[Download V1.0 for Windows x64](https://github.com/Dong-50/SuPeR-fit-kinetics-1-1/releases/download/V1.0/SuPeR.Fit.exe) · [Fitting guide](#fit-an-insight-export) · [Manual fit](#manual-fit) · [Validation](#validation) · [Python and CLI](#python-and-cli) · [Cite](CITATION.cff)

Drop an editable **Biacore 8K+ PowerPoint export** into the Windows app, select concentration curves by channel and click **One-click fit**. Compare starting values and constraints in one report to see whether a lower *K*<sub>D</sub> depends on fixing a rate constant. The Windows app runs offline. No Insight or Python installation is required.

Our independent **1:1 binding kinetics solver** accounts for mass transport. We refined the solver through large-scale comparisons with synthetic sensorgrams. **In the cases tested, final parameter values, U-values and all three QC colors matched the Insight reference results.** [Validation scope](#validation)

![SuPeR fit showing four simulated channels and six concentration curves in the light theme](sensorgrams.png)

*Both screenshots use synthetic sensorgrams.*

## Fit an Insight export

1. In **Biacore Insight Evaluation**, select **Home → Presentation**. Keep the run and method summaries, sample table, thumbnails and editable sensorgrams colored by analyte concentration. Screenshots and summary tables alone lack the point-by-point signals needed for fitting.
2. Run `SuPeR.Fit.exe` and drop in the PPTX. The app checks compatibility on import. Select at least two distinct positive concentrations per channel.
3. Choose a strategy and click **One-click fit**. You can switch channels, scroll and inspect curves while the fit runs. The app saves the HTML report beside the PPTX and opens it automatically. If the name is taken, it adds a number.

The first fit takes longer while the numerical routines compile. Use the controls at the upper right to switch between English and Chinese or the light and black-and-gold themes. Reports follow your language and theme.

| Research question | Strategy | What the solver does |
| --- | --- | --- |
| How does the default fit look? | **Default starts** | Fits both rates from the default starting values. Fastest option. |
| Does the starting point matter? | **Multiple starts** | Tries additional starting values while fitting both rates. |
| Does the result depend on a fixed rate? | **Allow fixed rate** | Fits both rates or holds either ka or kd fixed. |
| How do the results compare? | **All strategies** | Shows all three rankings in one report. |

**If no fit passes all three checks**, compare the default and multiple starts, then inspect the fixed-rate results. The standard search tries the available parameter combinations and retries with different starting values. A deeper search adds trials for combinations that have yet to pass all three checks. Neither search runs with **Default starts**. **Multiple starts** and **Allow fixed rate** share a search, so selecting just one mainly shortens the report.

## Read the rankings

Each channel shows up to 30 fits per strategy. Green fits pass all three quality checks for rate constants, parameter uniqueness (U) and bulk refractive index (RI). Orange fits follow for review. Within each color, fits are ranked by increasing unrounded *K*<sub>D</sub> = *k*<sub>d</sub> / *k*<sub>a</sub>. Hover over *K*<sub>D</sub> to see more digits in molar units.

Compare χ², U, the fit comments and any fixed values before interpreting the lowest *K*<sub>D</sub> found in this search. The parameter columns show **starting or fixed values**. Amber underlines mark adjusted fixed values. For fitted association (*k*<sub>on</sub>) and dissociation (*k*<sub>off</sub>) rates and individual QC results, use [JSON export](#python-and-cli).

<details>
<summary>Alternative starting values, unsuccessful searches and local processing</summary>

- **Shorter inputs.** Expand a top result to see an easier-to-enter alternative when the same parameter configuration passes all three checks and each starting value and *K*<sub>D</sub> is within 0.5% of the top result. The original result retains its rank.
- **No green fit.** If random retries also find no green fit, the percentage estimates a lower bound on the probability that one more trial under the same sampling rule will also miss. A green fit may still exist.
- **Local processing.** On first import the app sets up its runtime in `%LOCALAPPDATA%\SuPeRFit`. Later fits reuse the compiled routines from the local cache. The app uses up to 12 threads based on the number of points per channel and available logical processors. Close the window to stop processing. Once an export finishes, the app locks that export selection for the same file in the current session to prevent duplicate runs.

</details>

## Manual fit

Choose a channel, open **Manual fit** and select the curves. Enter starting values for ka, kd, Rmax, tc, RI and Drift. Choose a mode for each parameter.

| Mode | Meaning |
| --- | --- |
| G · Global | Fit one shared value across all selected curves. |
| L · Local | Fit a separate value for each curve. |
| C · Fixed | Keep the specified value unchanged. |

Enter a single number or, for local and fixed parameters, a comma-separated list in selected curve order. Rmax accepts `Ymax` and RI accepts `Ymax/5`. Scientific notation is supported.

![Manual fitting of synthetic sensorgrams with fitted curves, parameter estimates and three QC assessments](manual-fit.png)

Click **Run fit** to overlay the fitted curves and inspect final parameter values, *K*<sub>D</sub>, χ², U and the three QC messages in English. Local rate constants give a separate *K*<sub>D</sub> for each curve. Adjust the settings and refit without changing the one-click analysis. **Copy results** copies the full-precision values, settings and QC messages into a spreadsheet-ready table.

## Validation

We fitted the same synthetic sensorgrams from the same starting parameters and compared the results with **Biacore Insight Evaluation** reference records. We checked noisy, offset and zero-response traces, including cases that failed QC. The agreement reported above covers the inputs and metrics tested.

The [numerical solver](spr1/kernel.py), [fit controller](spr1/controller.py) and [quality checks](spr1/quality.py) run without vendor libraries. SuPeR fit implements its own [search and ranking](spr1/search.py) across starting values and parameter constraints.

## Python and CLI

Run the standalone Windows executable from PowerShell to save the full trial record alongside the HTML report. Replace `curves.pptx` with your file path.

```powershell
& ".\SuPeR.Fit.exe" --batch "curves.pptx" --lang en --theme light --cover --json
```

Alternatively, run from the repository root with Python 3.11 or 3.12.

```powershell
python -m pip install -r requirements.txt
python -m spr1 "curves.pptx" --lang en --export default
python -m spr1 "curves.pptx" --cover --refine 320 --json
```

| Option | Effect |
| --- | --- |
| `--export` | Choose `all`, `default`, `free` or `fixed` for all strategies, default starts, multiple starts or an allowed fixed rate, respectively. |
| `--cover` | Search across the available parameter combinations. |
| `--refine` | Set the maximum number of refinement trials from 0 to 320. |
| `--remove` | Apply **Remove ranges at start and end of injections**. |
| `--workers` | Set the thread count. |

In the JSON file, follow `channels` → channel name → `trials`. For completed numeric fits, `terminal` holds per-curve values in the order `ka, kd, Rmax, tc, RI, Drift`. Check `qc1`, `qc2` and `qc3` for rate, U and RI classifications when available.

## Build the Windows executable

Use Windows x64, standard CPython 3.12.1 x64 and the .NET Framework with WPF and a C# compiler. Run these commands from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: --no-deps -r windows/requirements-build.txt
.\.venv\Scripts\python.exe -B windows/build.py
```

The build produces `dist/SuPeR Fit.exe`. The script obtains the MSVC runtime from the specified scikit-learn distribution. See [LICENSE_AMD.txt](spr1/LICENSE_AMD.txt) for the AMD numerical code.

## Authors

1. Yidong Liu · [0009-0001-4400-7306](https://orcid.org/0009-0001-4400-7306)
2. Jiachen Li · [0009-0005-4611-1587](https://orcid.org/0009-0005-4611-1587)

[How to cite SuPeR fit](CITATION.cff)

**Source available. Free for non-commercial use only. Commercial use is prohibited.** Third-party components retain their own licenses.
