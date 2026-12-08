"""Run all notebooks in order, each in a fresh kernel (same as Restart & Run All), and save the outputs in place.

Usage (from the project folder):  python run_all.py            -> all four notebooks
                                  python run_all.py 03 04      -> only the notebooks whose name starts with 03 or 04

04_evaluation reads results/03_decision.json, so it is skipped if 03_models fails in the same run.
The notebook is saved after every cell, so the outputs so far are kept if a cell fails.
Progress is printed and written to run_all.log.
"""
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

warnings.filterwarnings("ignore", category=RuntimeWarning, module="zmq")

NOTEBOOK_DIR = Path(__file__).resolve().parent / "Notebooks"
NOTEBOOKS = ["01_eda.ipynb", "02_preparation.ipynb", "03_models.ipynb", "04_evaluation.ipynb"]
LOG = Path(__file__).resolve().parent / "run_all.log"


def log(text):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {text}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as file:
        file.write(line + "\n")


def keep_awake():
    # Windows only: ask the system not to go to sleep while this script runs (the screen may still turn off)
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED


def run(name):
    path = NOTEBOOK_DIR / name
    nb = nbformat.read(path, as_version=4)
    n_code = sum(cell.cell_type == "code" for cell in nb.cells)
    done = 0

    def after_cell(cell, cell_index, execute_reply):
        nonlocal done
        if cell.cell_type != "code":
            return
        done += 1
        first_line = cell.source.splitlines()[0] if cell.source else ""
        log(f"  {name}: cell {done}/{n_code} done  {first_line[:70]}")
        nbformat.write(nb, path)

    client = NotebookClient(nb, timeout=None, kernel_name="python3",
                            resources={"metadata": {"path": str(NOTEBOOK_DIR)}},   # Relative paths like ../Data work
                            on_cell_executed=after_cell)
    start = time.perf_counter()
    log(f"START {name}")
    try:
        client.execute()
        ok = True
    except CellExecutionError as error:
        log(f"ERROR in {name}:\n{str(error)[-2000:]}")
        ok = False
    nbformat.write(nb, path)
    log(f"{'END  ' if ok else 'FAILED'} {name} after {(time.perf_counter() - start) / 60:.1f} min")
    return ok


if __name__ == "__main__":
    selected = [nb for nb in NOTEBOOKS if not sys.argv[1:] or nb.startswith(tuple(sys.argv[1:]))]
    keep_awake()
    log(f"Run of {selected}")
    results = {}
    for name in selected:
        if name.startswith("04") and results.get("03_models.ipynb") is False:
            log("SKIP 04_evaluation.ipynb: 03_models.ipynb failed, so results/03_decision.json is not up to date")
            continue
        results[name] = run(name)
    log("Summary: " + ", ".join(f"{name} {'ok' if ok else 'FAILED'}" for name, ok in results.items()))
