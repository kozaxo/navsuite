import asyncio
import gzip
import pathlib as pl
import threading

import aspn23_lcm
import lcm
import pytest
from aiohttp import web
from conftest import REAL_DOWNLOAD
from navtools.aspn import AspnDecoderLcm
from navtools.io import FileDownloader, decompress, select_file
from navtools.io.downloader import add_parents, fetch_files_async, path_from_url
from navtools.io.file_selection import (
    _get_file_info,
    _is_binary_file,
    _list_files,
    _preview_file,
)
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

FILES = {"/a/b/data.txt": b"hello", "/a/b/data.txt.gz": gzip.compress(b"zipped")}


@pytest.fixture
def server():
    """Local HTTP server serving FILES; counts requests per path."""
    hits = {}

    async def handle(request):
        hits[request.path] = hits.get(request.path, 0) + 1
        if request.path not in FILES:
            raise web.HTTPNotFound()
        return web.Response(body=FILES[request.path])

    loop = asyncio.new_event_loop()
    runner = web.AppRunner(web.Application())
    runner.app.router.add_get("/{tail:.*}", handle)
    loop.run_until_complete(runner.setup())
    site = web.TCPSite(runner, "127.0.0.1", 0)
    loop.run_until_complete(site.start())
    port = site._server.sockets[0].getsockname()[1]
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()

    yield f"http://127.0.0.1:{port}", hits

    loop.call_soon_threadsafe(loop.stop)
    thread.join()
    loop.run_until_complete(runner.cleanup())
    loop.close()


@pytest.fixture
def downloader(tmp_path, monkeypatch):
    monkeypatch.setattr(FileDownloader, "download", REAL_DOWNLOAD)
    return FileDownloader(directory=tmp_path, disable_warning=True)


def test_download_caches_and_reloads(server, downloader, tmp_path):
    url, hits = server
    path = downloader.download(f"{url}/a/b/data.txt", url_parent_depth=1)
    assert path == tmp_path / "b" / "data.txt" and path.read_bytes() == b"hello"

    downloader.download(f"{url}/a/b/data.txt", url_parent_depth=1)
    assert hits["/a/b/data.txt"] == 1  # served from the cache

    downloader.download(f"{url}/a/b/data.txt", url_parent_depth=1, reload=True)
    assert hits["/a/b/data.txt"] == 2


def test_download_decompresses_and_drops_failures(server, downloader):
    url, _ = server
    paths = downloader.download([f"{url}/a/b/data.txt.gz", f"{url}/missing.txt"])
    assert paths.read_bytes() == b"zipped"  # the failed URL is dropped


def test_fetch_files_async_checks_lengths():
    with pytest.raises(RuntimeError):
        asyncio.run(fetch_files_async(["a", "b"], [pl.Path("a")]))


def test_expired_temp_directory_is_removed(monkeypatch, tmp_path):
    monkeypatch.setattr("tempfile.gettempdir", lambda: str(tmp_path))
    old = tmp_path / "navtools"
    old.mkdir()
    (old / "stale").touch()
    # every directory counts as expired; backdating it with os.utime is flaky on Windows, where
    # NTFS can apply the directory's own timestamp update from creating "stale" afterwards
    monkeypatch.setattr(FileDownloader, "TEMP_DIRECTORY_EXPIRATION_DAYS", -1)

    FileDownloader()
    assert old.is_dir() and not (old / "stale").exists()


def test_paths_from_urls():
    parent = pl.Path("/downloads")
    url = "https://example.com/data/files/document.txt"
    assert path_from_url(url, parent) == parent / "document.txt"
    assert (
        path_from_url(url, parent, url_parent_depth=2)
        == parent / "data/files/document.txt"
    )
    with pytest.raises(ValueError):
        add_parents(parent, pl.Path("/a/b.txt"), nparents=5)


def test_decompress(tmp_path):
    gz = tmp_path / "data.txt.gz"
    gz.write_bytes(gzip.compress(b"x"))
    assert decompress(gz) == tmp_path / "data.txt"
    single = tmp_path / "blob.gz"
    single.write_bytes(gzip.compress(b"y"))
    assert decompress(single).read_bytes() == b"y"
    with pytest.raises(ValueError):
        decompress(tmp_path / "data.zip")


# aspn
def test_aspn_decoder(tmp_path):
    header = aspn23_lcm.type_header()
    msg = aspn23_lcm.measurement_position()
    msg.header = header
    msg.time_of_validity = aspn23_lcm.type_timestamp()
    msg.reference_frame = 0
    msg.error_model = 0
    log_path = tmp_path / "test.log"
    log = lcm.EventLog(str(log_path), "w", overwrite=True)
    log.write_event(0, "position", msg.encode())
    log.write_event(1, "junk", b"\x00" * 16)
    log.close()

    events = list(lcm.EventLog(str(log_path)))
    decoder = AspnDecoderLcm(standard="ASPN23")
    standard, decoded = decoder.decode(events[0])
    assert standard == "ASPN23" and isinstance(decoded, aspn23_lcm.measurement_position)
    with pytest.warns(RuntimeWarning, match="junk"):
        assert decoder.decode(events[1]) is None


# file_selection
def test_file_helpers(tmp_path):
    (tmp_path / "b.toml").write_bytes(b"x = 1\n")  # write_text emits CRLF on Windows
    (tmp_path / "a.bin").write_bytes(b"\x00\x01")
    (tmp_path / "empty.txt").write_text("   \n")
    (tmp_path / "dir").mkdir()

    assert _list_files(tmp_path) == ["a.bin", "b.toml", "empty.txt"]
    assert _get_file_info(tmp_path / "b.toml")["size"] == "6B"
    assert _get_file_info(tmp_path / "nope")["size"] == "N/A"
    assert _preview_file(tmp_path / "b.toml") == "x = 1\n"
    assert "empty" in _preview_file(tmp_path / "empty.txt")
    assert "Error" in _preview_file(tmp_path / "nope")
    assert _is_binary_file(tmp_path / "a.bin") and not _is_binary_file(
        tmp_path / "b.toml"
    )
    assert _is_binary_file(tmp_path / "nope")


@pytest.mark.parametrize(
    "keys, expected",
    [
        ("\r", "a.toml"),
        ("\x1b[B\r", "b.toml"),
        ("\x1b[B\x1b[A\r", "a.toml"),
        ("\x11", None),
    ],
)
def test_select_file(tmp_path, keys, expected):
    (tmp_path / "a.toml").write_text("a = 1\n")
    (tmp_path / "b.toml").write_text("b = 2\n")
    with (
        create_pipe_input() as pipe,
        create_app_session(input=pipe, output=DummyOutput()),
    ):
        pipe.send_text(keys)
        result = select_file(str(tmp_path))
    assert result == (tmp_path / expected if expected else None)


def test_select_file_without_files(tmp_path):
    assert select_file(str(tmp_path / "missing")) is None
    assert select_file(str(tmp_path)) is None
