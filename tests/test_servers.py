"""Files on a web server, through fsspec, also after a fork."""

import os
import subprocess
import sys

import pytest
import torch

import torchhdf5 as h5

pytest.importorskip("aiohttp")

# A server that keeps its connections, and gives parts of the files in its folder.
SERVER = """
import re, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def do_HEAD(self):
        self.do_GET(with_content=False)

    def do_GET(self, with_content=True):
        kind, _, name = self.path[1:].rpartition("/")
        if not (Path(sys.argv[1]) / name).exists():
            return self.send_error(404)
        data = (Path(sys.argv[1]) / name).read_bytes()
        if kind == "slow" and "Range" in self.headers and not self.headers["Range"].startswith("bytes=0-"):
            time.sleep(60)
        part = kind != "whole" and re.fullmatch(r"bytes=(\\d+)-(\\d+)", self.headers.get("Range", ""))
        start, end = (int(part[1]), min(int(part[2]) + 1, len(data))) if part else (0, len(data))
        self.send_response(206 if part else 200)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start))
        if part:
            self.send_header("Content-Range", f"bytes {start}-{end - 1}/{len(data)}")
        self.end_headers()
        if with_content:
            self.wfile.write(data[start:end])

server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
print(server.server_port, flush=True)
server.serve_forever()
"""

# Each case is a process of its own, because it can hang.
CASE = """
import faulthandler, gc, os, signal, sys
import fsspec.implementations.http
import torch, torchhdf5 as h5
from torch.utils.data import DataLoader

# After a fork, PyTorch hangs with more.
torch.set_num_threads(1)

# If a process waits without end, it says where and ends. A new process has no alarm from the old one.
def wait_no_longer_than(seconds):
    if hasattr(signal, "alarm"):
        faulthandler.register(signal.SIGALRM, chain=True)
        signal.alarm(seconds)

wait_no_longer_than(35)

def ask(work):
    if child := os.fork():
        return os.waitstatus_to_exitcode(os.waitpid(child, 0)[1])
    wait_no_longer_than(30)
    code = 1
    try:
        code = 0 if work() else 2
    finally:
        os._exit(code)

def is_right(file):
    return torch.equal(file["numbers"][...], torch.arange(300_000).reshape(300, 1000))

address, case = sys.argv[1:]
file = h5.File(address + "/a.h5")
assert is_right(file)
if case == "open again":
    # Now only fsspec knows the connections, and it forgets them in the new process, which may collect them any time.
    del file
    for _ in range(5):
        assert ask(lambda: gc.collect() >= 0 and is_right(h5.File(address + "/a.h5"))) == 0
        assert is_right(h5.File(address + "/b.h5"))
elif case == "go on":
    for _ in range(5):
        assert ask(lambda: is_right(file)) == 0
        assert is_right(file) and is_right(h5.File(address + "/b.h5"))
else:
    loader = DataLoader(file["numbers"], batch_size=50, num_workers=3, multiprocessing_context=case)
    for _ in range(2):
        assert torch.equal(torch.cat(list(loader)), torch.arange(300_000).reshape(300, 1000))
        assert is_right(file)
print("done")
"""


@pytest.fixture(scope="module")
def address(tmp_path_factory):
    folder = tmp_path_factory.mktemp("server")
    for name in ("a.h5", "b.h5"):
        h5.save(folder / name, {"numbers": torch.arange(300_000).reshape(300, 1000)}, chunks=(10, 1000))
    with subprocess.Popen([sys.executable, "-c", SERVER, str(folder)], stdout=subprocess.PIPE, text=True) as server:
        yield f"http://127.0.0.1:{server.stdout.readline().strip()}"
        server.kill()


@pytest.mark.parametrize("case", ["open again", "go on", "fork", "spawn"])
def test_after_a_fork(address, case, tmp_path):
    if case != "spawn" and not hasattr(os, "fork"):
        pytest.skip("this system has no fork")
    (tmp_path / "case.py").write_text(CASE)
    if case == "spawn":
        # New processes import the program again.
        head, body = CASE.split("address, case =", 1)
        body = "address, case =" + body
        (tmp_path / "case.py").write_text(
            f"{head}\nif __name__ == '__main__':\n" + "".join(f"    {line}\n" for line in body.splitlines())
        )
    command = [sys.executable, str(tmp_path / "case.py"), address, case]
    # Windows takes longer to begin a process.
    limit = 200 if os.name == "nt" else 40
    done = subprocess.run(command, capture_output=True, text=True, timeout=limit, check=False)
    assert done.stdout == "done\n", done.stderr[-2000:]


def test_what_a_server_does_wrong(address):
    with pytest.raises(FileNotFoundError):
        h5.File(address + "/nothing.h5")
    # It sends all of the file, whatever somebody asks for.
    with pytest.raises((OSError, ValueError)):
        h5.File(address + "/whole/a.h5")["numbers"][...]


INTERRUPTED = """
import signal, sys, threading, time
import torchhdf5 as h5

main, is_done = threading.main_thread().ident, threading.Event()

def press():
    # Python misses a signal that comes right before it begins to wait. Then a person presses the keys again.
    while not is_done.wait(1):
        signal.pthread_kill(main, signal.SIGINT)
        time.sleep(4)

threading.Thread(target=press, daemon=True).start()
start = time.monotonic()
try:
    h5.File(sys.argv[1] + "/slow/a.h5")["numbers"][...]
except KeyboardInterrupt:
    is_done.set()
    print("done" if time.monotonic() - start < 20 else "late", flush=True)
"""


@pytest.mark.skipif(os.name == "nt", reason="Windows has no such signal")
def test_ctrl_c(address):
    """A server that does not answer does not hold a program that somebody wants to stop."""
    done = subprocess.run(
        [sys.executable, "-c", INTERRUPTED, address], capture_output=True, text=True, timeout=100, check=False
    )
    assert done.stdout == "done\n", done.stderr[-2000:]


def test_the_module_like_h5py(address):
    from torchhdf5 import h5py

    # There is no file on this computer that could have a lock.
    with h5py.File(address + "/a.h5") as file:
        assert file["numbers"][7, 5:7].tolist() == [7005, 7006]


class Counted:
    """A file that comes in rounds: who asks for something after an answer has come begins a new one."""

    def __init__(self, path):
        self.bytes, self.rounds = path.read_bytes(), 0
        self.size = len(self.bytes)

    def read_many(self, ranges):
        self.rounds += 1
        return [self.bytes[start:end] for start, end in ranges]


def test_samples_of_several_datasets_come_together(tmp_path):
    rows, dice = 3000, torch.Generator().manual_seed(0)
    numbers = {
        "image": torch.randint(256, (rows, 1000), dtype=torch.uint8, generator=dice),
        "label": torch.arange(rows),
        "weight": torch.rand(rows, generator=dice),
        "text": [f"number {i}" * (i % 50) for i in range(rows)],
        **{f"more{i}": torch.randint(9, (rows, 200), generator=dice) for i in range(6)},
    }
    h5.save(tmp_path / "a.h5", numbers, chunks=True, compression="gzip")
    source = Counted(tmp_path / "a.h5")
    near, far = h5.File(tmp_path / "a.h5"), h5.File(source)
    picks = ([5, 2999, 17, 1200], slice(100, 200), 7, torch.randint(rows, (64,), generator=dice).unique())
    for options in ({}, {"window": 5}, {"window": 3, "stride": 7, "pad": True}):
        some = h5.Samples({name: far[name] for name in numbers}, **options)
        same = h5.Samples({name: near[name] for name in numbers}, **options)
        for pick in picks if options == {} else ([5, 300, 17], 7):
            source.rounds = 0
            found, expected = some[pick], same[pick]
            assert found.keys() == expected.keys()
            for name, value in expected.items():
                assert torch.equal(found[name], value) if torch.is_tensor(value) else found[name] == value
            # The places of chunks, the chunks, and what the texts are, which some places lead to.
            assert source.rounds <= 6
    # What is wrong with one of them is an error, and not something that is missing.
    some = h5.Samples({name: far[name] for name in ("image", "label", "text")}, dtypes={"text": "float32"})
    with pytest.raises((TypeError, ValueError)):
        some[[1, 2]]
