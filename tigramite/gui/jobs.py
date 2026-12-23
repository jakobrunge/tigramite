"""Tigramite causal discovery for time series."""

# Author: Jakob Runge
#
# License: GNU General Public License v3.0
#
# Runs of the GUI in a separate process, so that a long run can be stopped.

import atexit
import multiprocessing
import os
import signal
import sys
import threading
import time
import weakref


# In the browser (Pyodide) there are no processes and only one thread
IN_BROWSER = sys.platform == 'emscripten'


def synchronous():
    """Whether jobs run in this process: for tests of the app
    (TIGRAMITE_GUI_SYNC), and in the browser (Pyodide has no processes, so
    there a run cannot be stopped)."""
    return bool(os.environ.get('TIGRAMITE_GUI_SYNC')
                or IN_BROWSER)


def _call(name, args):
    """('ok', result) of the function `name` of tigramite.gui.core called
    with `args`, or ('error', message)."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            from tigramite.gui import core
            return ('ok', getattr(core, name)(*args))
        except Exception as e:  # noqa: BLE001
            return ('error', str(e) or type(e).__name__)


def _end_with_parent():
    """Ends this process, and the processes it started, when the process
    of the GUI has ended (e.g. after a closed terminal)."""
    parent = multiprocessing.parent_process()
    if parent is None:
        return
    parent.join()
    try:
        os.killpg(0, signal.SIGTERM)
    except (AttributeError, OSError):
        pass
    os._exit(1)


def _worker(connection, name, args):
    """Sends the result of _call(name, args) through `connection`."""
    # An own process group, so that stopping the job also stops the
    # processes that it started (the workers of joblib).
    try:
        os.setpgid(0, 0)
    except (AttributeError, OSError):
        pass
    threading.Thread(target=_end_with_parent, daemon=True).start()
    # No warnings from the helper processes of joblib, which report what
    # they clean up after a stopped run.
    os.environ.setdefault('PYTHONWARNINGS', 'ignore')
    message = _call(name, args)
    try:
        connection.send(message)
    except Exception as e:  # noqa: BLE001 (e.g. a result that cannot be pickled)
        connection.send(('error', 'the result could not be returned: %s' % e))
    finally:
        connection.close()


def _terminate(process):
    """Stops a process of a job and the processes that it started."""
    for sig, fallback in (('SIGTERM', process.terminate),
                          ('SIGKILL', process.kill)):
        if not process.is_alive():
            return
        try:
            # the process group of _worker; it does not exist on Windows
            # and in the first moments of the process
            os.killpg(process.pid, getattr(signal, sig))
        except (AttributeError, OSError):
            fallback()
        process.join(3)


# Processes of running jobs: stopped when the GUI ends. They are not daemon
# processes, which could not start the worker processes of joblib.
_PROCESSES = weakref.WeakSet()
_EXIT_REGISTERED = False
# The browser session of every such process, if known
_SESSIONS = weakref.WeakKeyDictionary()


def _stop_all():
    for process in list(_PROCESSES):
        _terminate(process)


def stop_orphans(is_active):
    """Stops the jobs whose browser session has ended, e.g. after the page
    was reloaded: nothing can show their results or stop them any more.

    Parameters
    ----------
    is_active : callable
        is_active(session) says whether the session still exists.
    """
    for process, session in list(_SESSIONS.items()):
        if not is_active(session):
            _terminate(process)
            _SESSIONS.pop(process, None)


class Job:
    """A call of a function of tigramite.gui.core in a separate process.

    Parameters
    ----------
    name : str
        Name of the function in tigramite.gui.core.
    args : tuple
        Its arguments (they must be picklable).
    session : str, optional (default: None)
        Id of the browser session that started the job (see stop_orphans).
    """

    def __init__(self, name, args, session=None):
        self.started = time.time()
        self.result = None
        self.process = None
        self._deferred = None
        if IN_BROWSER:
            # The computation blocks the page, also its messages. So it
            # starts only when the page asks for the result again (poll),
            # after it has shown that the job runs.
            self._deferred = [False, name, args]
            return
        if synchronous():
            self.result = _call(name, args)
            return
        # 'spawn' is the default on macOS and Windows, and safe with threads
        context = multiprocessing.get_context('spawn')
        self._receive, send = context.Pipe(duplex=False)
        self.process = context.Process(target=_worker,
                                       args=(send, name, args))
        self.process.start()
        send.close()
        # Stop the process when the GUI ends (registered after the start,
        # so that it runs before multiprocessing waits for its processes)
        # and when the job is dropped, e.g. with its browser session.
        global _EXIT_REGISTERED
        if not _EXIT_REGISTERED:
            atexit.register(_stop_all)
            _EXIT_REGISTERED = True
        _PROCESSES.add(self.process)
        if session is not None:
            _SESSIONS[self.process] = session
        weakref.finalize(self, _terminate, self.process).atexit = False

    @property
    def can_stop(self):
        """Whether the running job can be stopped."""
        return self._deferred is None

    @property
    def seconds(self):
        """Seconds since the start."""
        return time.time() - self.started

    def poll(self):
        """None while the job runs, then ('ok', result) or ('error',
        message)."""
        if self.result is not None:
            return self.result
        if self._deferred is not None:
            announced, name, args = self._deferred
            if not announced:
                self._deferred[0] = True
                return None
            self.result = _call(name, args)
            return self.result
        try:
            if self._receive.poll():
                self.result = self._receive.recv()
            elif not self.process.is_alive():
                # the result may have arrived since the check above
                if self._receive.poll():
                    self.result = self._receive.recv()
                else:
                    self.result = ('error', 'the run ended without a '
                                   'result (exit code %s)'
                                   % self.process.exitcode)
        except (EOFError, OSError):
            self.result = ('error', 'the run ended without a result')
        if self.result is not None:
            self.process.join(5)
        return self.result

    def stop(self):
        """Stops the job."""
        if self.process is not None:
            _terminate(self.process)
        self.result = ('error', 'stopped')
