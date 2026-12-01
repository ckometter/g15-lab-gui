"""Windows that the tests open and close."""
import gc
import time

from PyQt6 import QtCore, QtTest, QtWidgets, sip


def close_window(window, timeout=10):
    """Close a window; one that still has to stop something refuses at first."""
    deadline = time.monotonic() + timeout
    while not sip.isdeleted(window) and not window.close() and time.monotonic() < deadline:
        QtTest.QTest.qWait(50)
    QtWidgets.QApplication.processEvents()


def dispose(window):
    """Delete a window the test has closed, with everything in it.

    Python keeps a closed window while anything refers to it, and a dashboard refers to itself
    through its buttons' lambdas: each closed one kept about 100 MB and 10,000 widgets. The suite
    then took up to 25 GB, crashed (exit code 139) when the PC ran out of memory, and a theme
    switch, which restyles every widget, took up to 40 minutes. The cycles are collected here,
    in the GUI thread: collected later by a worker thread, they would delete windows there.
    """
    if sip.isdeleted(window):
        return
    window.deleteLater()
    QtWidgets.QApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete.value)
    gc.collect()
