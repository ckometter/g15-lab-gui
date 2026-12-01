"""What a measurement tab does for the measurement queue (docs/MEASUREMENT_QUEUE.md).

A tab window mixes in QueueRunHooks and defines ``run_ended = QtCore.pyqtSignal(str, str)``
itself (PyQt signals belong to the QObject class). Then:

* ``open_queue_run()`` once Begin has started a run, and ``report_run_end(outcome, message)``
  when it has ended ("finished", "error" or "stopped"), once per run: the queue waits for it.
* ``tell_user(kind, title, text)`` in place of a message box: during a queued run
  (``queued_run`` set by the queue) it is a log line, so that no dialog waits for a click
  overnight; ``refuse_begin()`` also keeps why Begin did not start (``begin_blocked_reason``).
* ``queue_attributes()``: ``queue_record``, ``queue_entry``, ... for the run's files.

Dual-Gate Sweep and Position DGS have the same members of their own (Dual_gate_sweep_gui.py).
"""
from PyQt6 import QtWidgets


class QueueRunHooks:
    queue_title = "Measurement"
    # Set by the measurement queue for the run it starts ({"record", "entry", ...}).
    queued_run = None
    begin_blocked_reason = None
    # The last autosave of a run, for the queue's record.
    last_autosave_path = None
    _queue_run_open = False

    def tell_user(self, kind, title, text):
        """A message box ("information", "warning" or "critical"); for a queued run, a log line."""
        if self.queued_run is not None:
            print(f"{self.queue_title} (queue entry {self.queued_run.get('entry')}): {title}: {text}")
            return
        getattr(QtWidgets.QMessageBox, kind)(self, title, text)

    def refuse_begin(self, title, text, kind="warning"):
        """Begin does not start: say why and keep the reason for the queue."""
        self.begin_blocked_reason = str(text)
        self.tell_user(kind, title, str(text))

    def open_queue_run(self):
        self._queue_run_open = True

    def report_run_end(self, outcome, message=""):
        """Emit run_ended once for the run Begin started."""
        if not self._queue_run_open:
            return
        self._queue_run_open = False
        self.run_ended.emit(outcome, str(message or ""))

    def queue_attributes(self):
        return {f"queue_{key}": value for key, value in (self.queued_run or {}).items()}
