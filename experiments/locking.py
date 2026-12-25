from contextlib import contextmanager
import os
@contextmanager
def exclusive(root,readonly=False):
    # OS-managed lock releases on process termination.
    with (root/"run.lock").open("rb" if readonly else "a+b") as stream:
        stream.seek(0)
        try:
            if os.name=="nt":
                import msvcrt
                msvcrt.locking(stream.fileno(),msvcrt.LK_NBRLCK if readonly else msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Another launcher is using this run directory") from exc
        yield
