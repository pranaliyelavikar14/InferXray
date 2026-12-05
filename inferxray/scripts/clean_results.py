"""Delete the generated files in results/ (keeps .gitkeep; works on Windows, Linux, macOS).
Usage: python -m scripts.clean_results [--dir results]"""
import argparse, os, shutil

WORK_DIRS = (".staging", "last_failed_run")  # folders created by scripts.run_all


def clean(d):
    if not os.path.isdir(d):
        return None
    n = 0
    for name in os.listdir(d):
        path = os.path.join(d, name)
        if name == ".gitkeep":
            continue
        if os.path.isfile(path):
            os.remove(path); n += 1
        elif name in WORK_DIRS and os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True); n += 1
    return n


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="results")
    a = p.parse_args()
    n = clean(a.dir)
    print(f"{a.dir}/ does not exist: nothing to clean" if n is None else f"removed {n} item(s) from {a.dir}/")
