"""The Unraid form has to offer the same settings as compose.yaml."""

import re
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).parents[2]


def test_unraid_template_matches_compose():
    configs = ET.parse(ROOT / "templates/modelvault.xml").getroot().findall("Config")
    targets = {kind: {c.get("Target") for c in configs if c.get("Type") == kind} for kind in ("Port", "Path", "Variable")}
    compose = (ROOT / "compose.yaml").read_text()

    variables = set(re.findall(r"^ {6}([A-Z][A-Z0-9_]*):", compose, re.M))
    assert "PUID" in variables
    assert targets["Variable"] == variables, "Add new settings to both compose.yaml and templates/modelvault.xml"
    assert targets["Port"] == set(re.findall(r'^ {6}- "\$.*:(\d+)"$', compose, re.M))
    assert targets["Path"] == set(re.findall(r"^ {6}- \$\{.*\}:(/\w+)$", compose, re.M))
