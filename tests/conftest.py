import warnings

import pytest

warnings.filterwarnings("ignore")


@pytest.fixture(scope="session")
def adapter():
    from anatomica.adapter import ModelAdapter, set_determinism
    from anatomica.registry import get_spec

    set_determinism(0)
    return ModelAdapter.load(get_spec("fixture-tiny"), max_seq_len=64)


@pytest.fixture()
def settings(tmp_path):
    from anatomica.settings import Settings

    return Settings(home=tmp_path / "home")


@pytest.fixture()
def workbench(settings):
    from anatomica.workbench import Workbench

    wb = Workbench(settings, isolated_worker=False)
    yield wb
    wb.close()


PATCH_CFG = dict(
    kind="patching",
    model="fixture-tiny",
    clean_prompt="the capital of France is",
    corrupt_prompt="the capital of Italy is",
    target="Paris",
    alternative="Rome",
)
