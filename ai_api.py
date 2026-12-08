"""
Qt bridge for the [ Artificial Intelligence ] tab (issue #537).

Author: Usama Hashmi (GitHub: u-hashmi) - SE 640 Final, issue #537

Exposed to QML as `aiBackend`. Training and deployment run on a worker thread
(see ai_engine.py) so the GUI stays responsive; progress is sent back through
signals.
"""
import json
import threading
import traceback

from PySide6.QtCore import QObject, Property, Signal, Slot
from PySide6.QtWidgets import QFileDialog

import ai_engine


class AIBackend(QObject):
    logMessage = Signal(str)
    resultsReady = Signal(list)   # [{"klass": str, "precision": str}, ...]
    busyChanged = Signal()
    datasetChanged = Signal()

    def __init__(self):
        super().__init__()
        self._busy = False
        self._dataset = ""
        self._live = False

    def _get_busy(self):
        return self._busy

    def _set_busy(self, value):
        self._busy = value
        self.busyChanged.emit()

    busy = Property(bool, _get_busy, notify=busyChanged)

    def _get_dataset(self):
        return self._dataset

    datasetPath = Property(str, _get_dataset, notify=datasetChanged)

    @Slot()
    def chooseDataset(self):
        folder = QFileDialog.getExistingDirectory(None, "Select brainwave dataset folder")
        if folder:
            self._dataset = folder
            self.datasetChanged.emit()
            self.logMessage.emit(f"Dataset folder: {folder}")

    @Slot()
    def useSyntheticData(self):
        self._dataset = ""
        self.datasetChanged.emit()
        self.logMessage.emit("Dataset: BrainFlow synthetic data")

    @Slot(bool)
    def setLiveData(self, live):
        self._live = live

    @Slot(str, str, str)
    def train(self, model, framework, params_json):
        params = json.loads(params_json)
        self._run(f"Training {model} with {framework}...", self._train, model, framework, params)

    @Slot(str, str)
    def deploy(self, model, framework):
        self._run(f"Deploying {model} with {framework}...", self._deploy, model, framework)

    def _run(self, message, target, *args):
        if self._busy:
            self.logMessage.emit("Busy: wait for the current job to finish")
            return
        self._set_busy(True)
        self.logMessage.emit(message)

        def worker():
            try:
                target(*args)
            except Exception as e:
                traceback.print_exc()
                self.logMessage.emit(f"Error: {e}")
            finally:
                self._set_busy(False)

        threading.Thread(target=worker, daemon=True).start()

    def _train(self, model, framework, params):
        result = ai_engine.train(model, framework, params, self._dataset, self.logMessage.emit)
        self.resultsReady.emit([
            {"klass": label.capitalize(), "precision": f"{p:.2f}"}
            for label, p in zip(result["classes"], result["precision"])
        ])
        self.logMessage.emit(f"Training done in {result['seconds']:.1f}s - "
                             f"test accuracy {result['accuracy']:.2f}, saved {result['path']}")

    def _deploy(self, model, framework):
        result = ai_engine.deploy(model, framework, self._live, self.logMessage.emit)
        self.resultsReady.emit([
            {"klass": label.capitalize(), "precision": f"{share:.2f}"}
            for label, share in zip(result["classes"], result["share"])
        ])
        self.logMessage.emit(f"Prediction: {result['prediction']}  (votes {result['votes']})")
