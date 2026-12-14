"""A process that is ended together with everything it started (a Windows job object).

Ending a process by its tree of parent processes misses a descendant whose parent has already
exited; membership of a job does not depend on the parents.
"""

from __future__ import annotations

import ctypes
import subprocess
from collections.abc import Sequence
from ctypes import wintypes
from typing import Any

_CREATE_SUSPENDED = 0x00000004
_KILL_ON_JOB_CLOSE = 0x00002000
_EXTENDED_LIMIT_INFORMATION = 9
_EXIT_WAIT_SECONDS = 30


class _BasicLimits(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _BasicLimits),
        ("IoInfo", ctypes.c_uint64 * 6),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


def _windows() -> tuple[Any, Any]:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = (
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
    )
    kernel32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    kernel32.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    ntdll = ctypes.WinDLL("ntdll")
    ntdll.NtResumeProcess.argtypes = (wintypes.HANDLE,)
    return kernel32, ntdll


class ProcessTree:
    """Start ``arguments`` in a job of their own; :meth:`close` ends every process in it."""

    def __init__(self, arguments: Sequence[str], **popen: Any) -> None:
        self._kernel32, ntdll = _windows()
        self._job = self._kernel32.CreateJobObjectW(None, None)
        if not self._job:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            limits = _ExtendedLimits()
            limits.BasicLimitInformation.LimitFlags = _KILL_ON_JOB_CLOSE
            if not self._kernel32.SetInformationJobObject(
                self._job, _EXTENDED_LIMIT_INFORMATION, ctypes.byref(limits), ctypes.sizeof(limits)
            ):
                raise ctypes.WinError(ctypes.get_last_error())
            # Suspended until it is in the job, so that it cannot start a process outside it.
            self.process = subprocess.Popen(
                list(arguments), creationflags=_CREATE_SUSPENDED, **popen
            )
            handle = wintypes.HANDLE(int(self.process._handle))
            if not self._kernel32.AssignProcessToJobObject(self._job, handle):
                failure = ctypes.WinError(ctypes.get_last_error())
                self.process.kill()
                raise failure
            ntdll.NtResumeProcess(handle)
        except BaseException:
            self._kernel32.CloseHandle(self._job)
            raise

    def close(self) -> None:
        """End the processes that still run and release the job. May be called again."""
        if self._job is None:
            return
        job, self._job = self._job, None
        try:
            self._kernel32.TerminateJobObject(job, 1)
            self.process.wait(_EXIT_WAIT_SECONDS)
        finally:
            self._kernel32.CloseHandle(job)
