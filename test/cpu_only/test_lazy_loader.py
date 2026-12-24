import importlib
import pickle
import sys

import pytest

from dataflow.utils import registry


pytestmark = pytest.mark.cpu


@pytest.fixture
def lazy_package(tmp_path, monkeypatch):
    # Mirror the package layout so the loader resolves paths from the temporary root.
    monkeypatch.setattr(registry, "__file__", str(tmp_path / "dataflow/utils/registry.py"))
    source = tmp_path / "sample_ops/operators.py"
    source.parent.mkdir()
    source.write_text("class First: pass\nclass Second: pass\n", encoding="utf-8")

    exports = {name: ("sample_ops/operators.py", name) for name in ("First", "Second")}
    package = registry.LazyLoader("sample_ops", "sample_ops", exports)
    monkeypatch.setitem(sys.modules, "sample_ops", package)
    yield package, source
    sys.modules.pop("sample_ops.operators", None)


def test_loading_another_class_preserves_pickle_identity(lazy_package):
    package, _ = lazy_package
    first = package.First()
    second = package.Second

    module = importlib.import_module("sample_ops.operators")
    assert module.Second is second
    assert type(pickle.loads(pickle.dumps(first))) is module.First


def test_submodule_import_outside_package_root(lazy_package, tmp_path, monkeypatch):
    package, _ = lazy_package
    monkeypatch.chdir(tmp_path.parent)

    module = importlib.import_module("sample_ops.operators")
    assert package.First is module.First


def test_failed_import_does_not_cache_partial_module(lazy_package):
    package, source = lazy_package
    source.write_text("class First: pass\nraise RuntimeError('incomplete')\n", encoding="utf-8")

    for _ in range(2):
        with pytest.raises(RuntimeError, match="incomplete"):
            package.First


def test_registry_enumerates_lazy_exports(lazy_package, monkeypatch):
    package, _ = lazy_package
    monkeypatch.setattr(registry.OPERATOR_REGISTRY, "loader_map", {"sample_ops": package})

    registry.OPERATOR_REGISTRY._get_all()

    assert set(package._loaded_classes) == {"First", "Second"}
