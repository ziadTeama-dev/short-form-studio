"""Minimal stand-in test runner for environments without network access to
install pytest. Supports the subset of pytest features this test suite
actually uses: bare `def test_x(): assert ...` functions, `tmp_path` and
`monkeypatch` fixtures, `pytest.skip`, and unittest.TestCase classes.
"""
import importlib
import inspect
import shutil
import sys
import tempfile
import traceback
import types
import unittest
from pathlib import Path


class SkipTest(Exception):
    pass


class _PytestShim(types.ModuleType):
    def skip(self, reason=""):
        raise SkipTest(reason)

    class mark:
        @staticmethod
        def parametrize(*a, **k):
            def deco(fn):
                return fn
            return deco

        skip = staticmethod(lambda *a, **k: (lambda fn: fn))


sys.modules.setdefault("pytest", _PytestShim("pytest"))


class MonkeyPatch:
    def __init__(self):
        self._undo = []

    def setattr(self, target, name, value=None, raising=True):
        if value is None and isinstance(name, str) and "." in name:
            raise ValueError("use object,attr,value form")
        obj = target
        old = getattr(obj, name, None)
        had = hasattr(obj, name)
        self._undo.append((obj, name, had, old))
        setattr(obj, name, value)

    def undo(self):
        for obj, name, had, old in reversed(self._undo):
            if had:
                setattr(obj, name, old)
            else:
                try:
                    delattr(obj, name)
                except AttributeError:
                    pass
        self._undo.clear()


def run_module_functions(modname: str, results: dict):
    mod = importlib.import_module(modname)
    for name, obj in vars(mod).items():
        if not (name.startswith("test_") and inspect.isfunction(obj)):
            continue
        sig = inspect.signature(obj)
        kwargs = {}
        cleanup = []
        try:
            for pname in sig.parameters:
                if pname == "tmp_path":
                    d = Path(tempfile.mkdtemp())
                    kwargs["tmp_path"] = d
                elif pname == "monkeypatch":
                    mp = MonkeyPatch()
                    kwargs["monkeypatch"] = mp
                    cleanup.append(mp.undo)
                else:
                    raise SkipTest(f"unsupported fixture: {pname}")
            obj(**kwargs)
            results[f"{modname}.{name}"] = "PASS"
        except SkipTest as e:
            results[f"{modname}.{name}"] = f"SKIP ({e})"
        except Exception:
            results[f"{modname}.{name}"] = "FAIL\n" + traceback.format_exc()
        finally:
            for c in cleanup:
                c()


def run_unittest_classes(modname: str, results: dict):
    mod = importlib.import_module(modname)
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(mod)
    if suite.countTestCases() == 0:
        return
    runner = unittest.TextTestRunner(stream=sys.stdout, verbosity=0)
    result = runner.run(suite)
    results[f"{modname} (unittest)"] = (
        f"PASS ({result.testsRun} tests)"
        if result.wasSuccessful()
        else f"FAIL ({len(result.failures)} failures, {len(result.errors)} errors)"
    )


def main():
    sys.path.insert(0, ".")
    test_dir = Path("tests")
    modnames = sorted(
        f"tests.{p.stem}" for p in test_dir.glob("test_*.py")
    )
    results: dict[str, str] = {}
    for modname in modnames:
        try:
            run_module_functions(modname, results)
            run_unittest_classes(modname, results)
        except Exception:
            results[f"{modname} (import)"] = "FAIL\n" + traceback.format_exc()

    passed = sum(1 for v in results.values() if v.startswith("PASS"))
    skipped = sum(1 for v in results.values() if v.startswith("SKIP"))
    failed = sum(1 for v in results.values() if v.startswith("FAIL"))

    print("\n" + "=" * 70)
    for k, v in results.items():
        status = v.splitlines()[0]
        print(f"{status:12s} {k}")
    print("=" * 70)
    for k, v in results.items():
        if v.startswith("FAIL"):
            print(f"\n----- {k} -----\n{v}")
    print(f"\nTOTAL: {passed} passed, {skipped} skipped, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
