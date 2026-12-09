r"""Windows integration tests for the real notification-area tray icon.

Run with::

    .venv\Scripts\python.exe design\traytest.py

These tests create a real message-only window and register a real
Shell_NotifyIcon entry. They catch startup failures which a nonzero HWND alone
would miss.
"""
from __future__ import annotations

import os
import json
import sys
import tempfile
import threading
import time
import unittest
from ctypes import wintypes

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP_DIR)

import ctypes

from feedback import NOTIFYICONDATA, TrayIcon
from unittest.mock import patch

import numpy as np

from dictate import Config, Transcriber


class TrayIconTests(unittest.TestCase):
    def setUp(self) -> None:
        self.actions: list[tuple[str, str | None]] = []
        self.tray = TrayIcon(
            lambda _msg: None,
            lambda: self.actions.append(("exit", None)),
            lambda: self.actions.append(("unload", None)),
            lambda: self.actions.append(("load", None)),
            lambda spec: self.actions.append(("switch", spec)),
            [("q4 GGML", "ggml-model-q4_0.bin"), ("base", "base")],
        )

    def tearDown(self) -> None:
        self.tray.close()

    def test_icon_is_registered_with_shell_in_unloaded_state(self) -> None:
        """A live HWND is not enough; Shell_NotifyIcon must own the icon."""
        self.tray.open()
        time.sleep(0.1)  # let the tray thread finish its startup path

        self.assertTrue(self.tray._thread and self.tray._thread.is_alive(),
                        "tray message-pump thread died during startup")
        self.assertEqual(self.tray._state, "unloaded_idle")
        self.assertTrue(hasattr(self.tray, "_nid"),
                        "tray startup never reached Shell_NotifyIcon(NIM_ADD)")

        query = NOTIFYICONDATA()
        query.cbSize = ctypes.sizeof(query)
        query.hWnd = self.tray._hwnd
        query.uID = 1
        query.uFlags = TrayIcon.NIF_TIP
        shell32 = ctypes.WinDLL("shell32", use_last_error=True)
        shell32.Shell_NotifyIconW.argtypes = [
            wintypes.DWORD, ctypes.POINTER(NOTIFYICONDATA)]
        shell32.Shell_NotifyIconW.restype = wintypes.BOOL
        self.assertTrue(
            shell32.Shell_NotifyIconW(3, ctypes.byref(query)),
            "Windows does not have this app's tray icon registered",
        )

    def test_model_loaded_state_keeps_idle_phase(self) -> None:
        """Loading/unloading changes the model family without losing phase."""
        self.tray._state = "unloaded_idle"
        self.tray.set_model_loaded(True)
        self.assertEqual(self.tray._state, "loaded_idle")
        self.tray.set_state("loaded_listening")
        self.tray.set_model_loaded(False)
        self.assertEqual(self.tray._state, "unloaded_listening")

    def test_menu_results_dispatch_load_unload_switch_and_exit(self) -> None:
        """Each native menu command reaches its real tray callback."""
        self.tray._dispatch_menu_result(self.tray._MENU_UNLOAD)
        self.tray._dispatch_menu_result(self.tray._MENU_LOAD)
        self.tray._dispatch_menu_result(self.tray._MENU_SWITCH_MODEL_BASE + 1)
        self.tray._dispatch_menu_result(self.tray._MENU_EXIT)
        time.sleep(0.25)  # callbacks run after the native popup has closed
        self.assertCountEqual(self.actions, [
            ("unload", None),
            ("load", None),
            ("switch", "base"),
            ("exit", None),
        ])


class ModelMemoryTests(unittest.TestCase):
    def test_dictation_after_forced_unload_reloads_model(self) -> None:
        """Transcribing after a tray unload reloads the model automatically."""
        created_specs: list[str] = []

        class Backend:
            def __init__(self, cfg: Config) -> None:
                self.ready = True
                created_specs.append(cfg.model)

            def wait_ready(self, timeout: float) -> bool:
                return self.ready

            def unload(self) -> None:
                self.ready = False

            def transcribe(self, _audio: np.ndarray) -> str:
                return "reloaded transcript"

            def transcribe_words(self, _audio, use_prompt: bool = False) -> tuple:
                return ()

        cfg = Config()
        with patch("dictate.make_transcriber", side_effect=Backend):
            transcriber = Transcriber(cfg)
            self.assertTrue(transcriber.wait_ready(2))
            self.assertTrue(transcriber.loaded)

            transcriber.unload()
            self.assertFalse(transcriber.loaded)

            result: list[str] = []
            worker = threading.Thread(
                target=lambda: result.append(
                    transcriber.transcribe(np.zeros(16000, dtype=np.float32))),
                daemon=True,
            )
            worker.start()
            worker.join(2)

            self.assertFalse(worker.is_alive(),
                             "transcribe blocked instead of reloading an unloaded model")
            self.assertEqual(result, ["reloaded transcript"])
            self.assertEqual(created_specs, [cfg.model, cfg.model])
            self.assertTrue(transcriber.loaded)
            transcriber.unload()

    def test_switch_model_reloads_the_selected_spec(self) -> None:
        """Switching from the tray replaces the backend with the chosen spec."""
        created_specs: list[str] = []

        class Backend:
            def __init__(self, cfg: Config) -> None:
                self.ready = True
                self.spec = cfg.model
                created_specs.append(self.spec)

            def wait_ready(self, timeout: float) -> bool:
                return self.ready

            def unload(self) -> None:
                self.ready = False

            def transcribe(self, _audio: np.ndarray) -> str:
                return self.spec

            def transcribe_words(self, _audio, use_prompt: bool = False) -> tuple:
                return ()

        cfg = Config()
        with patch("dictate.make_transcriber", side_effect=Backend):
            transcriber = Transcriber(cfg)
            self.assertTrue(transcriber.wait_ready(2))
            transcriber.switch_model("base")
            self.assertTrue(transcriber.wait_ready(2))
            self.assertTrue(transcriber.loaded)
            self.assertEqual(cfg.model, "base")
            self.assertEqual(created_specs, ["ggml-model-q4_0.bin", "base"])
            transcriber.unload()

    def test_selected_model_is_saved_without_overwriting_other_settings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "config.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump({"hotkey": "ctrl+shift+d", "model": "old"}, fh)
            cfg = Config.load(path)
            cfg.save_model("small")
            with open(path, "r", encoding="utf-8") as fh:
                saved = json.load(fh)
            self.assertEqual(saved["model"], "small")
            self.assertEqual(saved["hotkey"], "ctrl+shift+d")


if __name__ == "__main__":
    unittest.main(verbosity=2)
