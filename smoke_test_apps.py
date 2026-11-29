"""Smoke test del whitelist de apps. Uso:
    python smoke_test_apps.py            # dry-run: solo verifica PATH
    python smoke_test_apps.py --launch   # además abre cada app 2s y termina
    python smoke_test_apps.py --json    # salida JSON
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APPS_JSON = ROOT / "data" / "apps.json"


def check_app(name, app):
    cmd = app.get("cmd") or ""
    args = app.get("args") or []
    if os.path.isabs(cmd):
        ok = os.path.exists(cmd)
        return {
            "name": name,
            "status": "ok" if ok else "fail",
            "detail": f"{cmd} existe (ruta absoluta)" if ok else f"{cmd} no existe (ruta absoluta)",
        }
    which = shutil.which(cmd) if cmd else None
    if which:
        return {"name": name, "status": "ok", "detail": f"{cmd} en PATH"}
    if cmd == "explorer.exe" and args and (str(args[0]).startswith("shell:") or str(args[0]).startswith("ms-")):
        return {"name": name, "status": "ok", "detail": f"{cmd} + {args[0]} (convención explorer OK)"}
    return {"name": name, "status": "fail", "detail": f"{cmd} no está en PATH"}


def launch_app(name, app):
    cmd = app.get("cmd") or ""
    args = list(app.get("args") or [])
    proc = subprocess.Popen([cmd, *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
    time.sleep(2)
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except Exception:
        proc.kill()
    return {"name": name, "status": "launched", "detail": "proceso arrancó y se terminó"}


def main():
    launch = "--launch" in sys.argv
    as_json = "--json" in sys.argv
    apps = json.loads(APPS_JSON.read_text(encoding="utf-8"))
    results = []
    for name, app in apps.items():
        res = check_app(name, app)
        if launch and res["status"] == "ok":
            res = launch_app(name, app)
        results.append(res)
    if as_json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    else:
        for r in results:
            mark = "OK " if r["status"] in ("ok", "launched") else "FAIL"
            print(f"[{mark}] {r['name']}: {r['detail']}")
    return 0 if all(r["status"] in ("ok", "launched") for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
