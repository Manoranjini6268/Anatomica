"""Hatch build hook: bundle the built UI and example suites into release wheels only.

Editable installs (`pip install -e .`) skip this, so Python-only development and CI work without
building the UI. A release wheel without the UI would serve no pages, so that fails loudly instead.
"""

from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version: str, build_data: dict) -> None:
        if self.target_name != "wheel" or version == "editable":
            return
        root = Path(self.root)
        web = root / "web" / "dist"
        if not (web / "index.html").exists():
            raise RuntimeError("web/dist is missing: build the UI first (cd web && npm ci && npm run build)")
        build_data["force_include"][str(web)] = "anatomica/_web"
        build_data["force_include"][str(root / "examples" / "suites")] = "anatomica/_examples/suites"
