# Contributing to BestFit ML Platform

Thanks for your interest! Bug reports, ideas and pull requests are welcome.

## Reporting a problem

Open an [issue](https://github.com/WalidDataLab/Bestfit-ML-Platform/issues) and include:

- what you did and what you expected,
- the error message (on the Windows app, the log files are in `%LOCALAPPDATA%\BestFitML`),
- your operating system and, when running from source, your Python version.

Please do not attach confidential datasets.

## Development setup

```bash
git clone https://github.com/WalidDataLab/Bestfit-ML-Platform.git
cd Bestfit-ML-Platform
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest
python run.py
```

## Pull requests

1. Create a branch from `main`.
2. Keep the engine (`automl/`) free of web dependencies, and keep the UI talking to the API only.
3. Never use the test split for model choice, tuning or ranking.
4. Never invent metrics or resource measurements; report failures instead of hiding them.
5. Add or update tests, and make sure `python -m pytest` passes.
6. Describe the change and how you tested it.

## Building the Windows application locally

```bash
pip install pyinstaller
pyinstaller packaging/bestfit.spec --noconfirm
dist\BestFitML\BestFitML.exe --selftest      # end-to-end check, exit code 0 = OK
iscc /DAppVersion=1.0.0 packaging\installer.iss   # needs Inno Setup 6
```
