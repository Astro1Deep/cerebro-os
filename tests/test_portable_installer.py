import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from cerebro_release.installer import _create_verified_venv


class PortableInstallerTests(unittest.TestCase):
    def test_venv_pip_launcher_runs_from_the_final_directory(self):
        with tempfile.TemporaryDirectory(prefix="Cerebro beta ") as directory:
            python = _create_verified_venv(Path(directory), Path(sys.executable))
            pip = python.with_name("pip.exe" if os.name == "nt" else "pip")
            result = subprocess.run([str(pip), "--version"], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            expected = subprocess.check_output([str(python), "-m", "pip", "--version"], text=True)
            self.assertEqual(result.stdout, expected)

    def test_powershell_wrappers_report_missing_python(self):
        shell = shutil.which("pwsh") or shutil.which("powershell")
        if shell is None:
            self.skipTest("PowerShell unavailable")
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as empty:
            for script in ("install.ps1", "patch.ps1"):
                with self.subTest(script=script):
                    result = subprocess.run(
                        [shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(root / script), "--help"],
                        cwd=empty, env={**os.environ, "PATH": empty}, capture_output=True,
                    )
                    self.assertNotEqual(result.returncode, 0)
