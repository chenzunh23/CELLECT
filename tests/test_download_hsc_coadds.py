"""Network failure recovery and concurrent HSC directory discovery."""

import base64
import contextlib
import http.client
import http.server
import io
import json
import socket
import ssl
import tempfile
import threading
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

import download_hsc_coadds as downloader


DIRECTORY = "https://archive.example/NB0816/8524/6,2/"
LISTING = b'<a href="calexp-test.fits">FITS</a>'


def http_error(code):
    return urllib.error.HTTPError(DIRECTORY, code, "test response", {}, None)


def response(payload, *, status=200, headers=None):
    result = io.BytesIO(payload)
    result.headers = {"Content-Length": str(len(payload))}
    result.headers.update(headers or {})
    result.status = status
    return result


class ScanRetryTests(unittest.TestCase):
    def discover(self, fetcher, retries=3):
        return downloader.discover_fits_with_retries(
            mock.Mock(), DIRECTORY, {"calexp"}, timeout=1,
            retries=retries, delay=0, fetcher=fetcher,
        )

    def test_transport_errors_retry_and_recover(self):
        errors = [
            http.client.RemoteDisconnected("closed without response"),
            http.client.IncompleteRead(b"partial", 10),
            ConnectionResetError("reset"),
            TimeoutError("timed out"),
            urllib.error.URLError("unreachable"),
            ssl.SSLEOFError(8, "UNEXPECTED_EOF_WHILE_READING"),
            urllib.error.URLError(ssl.SSLEOFError(8, "UNEXPECTED_EOF_WHILE_READING")),
        ]
        for error in errors:
            with self.subTest(error=type(error).__name__):
                fetcher = mock.Mock(side_effect=[error, LISTING])
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(self.discover(fetcher), [DIRECTORY + "calexp-test.fits"])
                self.assertEqual(fetcher.call_count, 2)

    def test_temporary_http_errors_retry(self):
        for code in [408, 429, 500, 502, 503, 504]:
            with self.subTest(code=code):
                fetcher = mock.Mock(side_effect=[http_error(code), LISTING])
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(len(self.discover(fetcher)), 1)
                self.assertEqual(fetcher.call_count, 2)

    def test_missing_or_unauthorized_directory_does_not_retry(self):
        for code in [401, 403, 404]:
            with self.subTest(code=code):
                fetcher = mock.Mock(side_effect=http_error(code))
                with self.assertRaises(urllib.error.HTTPError) as raised:
                    self.discover(fetcher)
                self.assertEqual(raised.exception.code, code)
                self.assertEqual(fetcher.call_count, 1)

    def test_disconnect_exhausts_bounded_attempts(self):
        fetcher = mock.Mock(side_effect=http.client.RemoteDisconnected("closed"))
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(http.client.RemoteDisconnected):
                self.discover(fetcher, retries=3)
        self.assertEqual(fetcher.call_count, 3)

    def test_ssl_retry_builds_a_fresh_opener(self):
        broken, healthy = mock.Mock(), mock.Mock()
        broken.open.side_effect = urllib.error.URLError(ssl.SSLEOFError(8, "unexpected EOF"))
        healthy.open.return_value = response(LISTING)
        factory = mock.Mock(side_effect=[broken, healthy])
        with contextlib.redirect_stderr(io.StringIO()):
            urls = downloader.discover_fits_with_retries(
                mock.Mock(), DIRECTORY, {"calexp"}, timeout=1,
                retries=2, delay=0, opener_factory=factory,
            )
        self.assertEqual(urls, [DIRECTORY + "calexp-test.fits"])
        self.assertEqual(factory.call_count, 2)
        broken.open.assert_called_once()
        healthy.open.assert_called_once()

    def test_scan_backoff_grows_between_attempts(self):
        fetcher = mock.Mock(side_effect=[
            http.client.RemoteDisconnected("closed"),
            http.client.RemoteDisconnected("closed"),
            http.client.RemoteDisconnected("closed"),
            LISTING,
        ])
        with mock.patch.object(downloader.time, "sleep") as sleep, contextlib.redirect_stderr(io.StringIO()):
            downloader.discover_fits_with_retries(
                mock.Mock(), DIRECTORY, {"calexp"}, timeout=1,
                retries=4, delay=2, fetcher=fetcher,
            )
        self.assertEqual(sleep.call_args_list, [mock.call(2), mock.call(4), mock.call(8)])

    def test_disconnect_during_basic_auth_is_retried(self):
        expected = "Basic " + base64.b64encode(b"test-user:test-password").decode()
        authenticated_requests = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.headers.get("Authorization") != expected:
                    self.send_response(401)
                    self.send_header("WWW-Authenticate", 'Basic realm="test archive"')
                    self.end_headers()
                    return
                authenticated_requests.append(self.path)
                if len(authenticated_requests) == 1:
                    self.connection.shutdown(socket.SHUT_RDWR)
                    self.close_connection = True
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(LISTING)))
                self.end_headers()
                self.wfile.write(LISTING)

            def log_message(self, *args):
                pass

        with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}/archive/"
                with mock.patch.object(downloader.urllib.request, "getproxies", return_value={}):
                    opener = downloader.build_opener(url, "test-user", "test-password")
                with contextlib.redirect_stderr(io.StringIO()):
                    urls = downloader.discover_fits_with_retries(
                        opener, url, {"calexp"}, timeout=2, retries=2, delay=0,
                    )
                self.assertEqual(urls, [url + "calexp-test.fits"])
                self.assertEqual(len(authenticated_requests), 2)
            finally:
                server.shutdown()
                thread.join(timeout=2)


class DownloadRecoveryTests(unittest.TestCase):
    def seed_partial(self, dest, payload=b"abc", *, etag='"v1"', modified=None):
        part = dest.with_suffix(".fits.part")
        part.write_bytes(payload)
        downloader.partial_metadata_path(part).write_text(json.dumps({
            "url": DIRECTORY + dest.name, "size": 8,
            "etag": etag, "last_modified": modified,
        }))
        return part

    def download(self, opener, dest, **overrides):
        options = dict(
            opener=opener,
            task=downloader.DownloadTask(DIRECTORY + dest.name, dest, "NB0816", "6,2"),
            timeout=1, retries=2, overwrite=False, overwrite_smaller=False,
            size_check=True, heavy_footprint_check=False, heavy_footprint_min_rows=1,
            heavy_footprint_min_ref_fraction=0.05, download_backend="python",
            wget_bin="wget", username=None, password=None, proxy=None,
            content_length_func=None, progress=None,
        )
        options.update(overrides)
        with mock.patch.object(downloader.time, "sleep"):
            return downloader.download_one(**options)

    def test_head_disconnect_returns_unknown_size(self):
        opener = mock.Mock()
        opener.open.side_effect = http.client.RemoteDisconnected("closed")
        self.assertIsNone(downloader.content_length(opener, DIRECTORY, timeout=1))

    def test_existing_file_head_error_is_retried_without_overwriting(self):
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root) / "calexp-test.fits"
            dest.write_bytes(b"existing")
            opener = mock.Mock()
            opener.open.side_effect = [http_error(503), response(b"existing")]
            self.assertTrue(self.download(opener, dest).startswith("SKIP"))
            self.assertEqual(dest.read_bytes(), b"existing")
            self.assertEqual(opener.open.call_count, 2)

    def test_partial_download_is_replaced_only_after_complete_retry(self):
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root) / "calexp-test.fits"
            opener = mock.Mock()
            opener.open.side_effect = [response(b"bad"), response(b"complete")]
            lengths = mock.Mock(return_value=len(b"complete"))
            self.assertTrue(self.download(opener, dest, content_length_func=lengths).startswith("OK"))
            self.assertEqual(dest.read_bytes(), b"complete")
            self.assertFalse(dest.with_suffix(".fits.part").exists())

    def test_exhausted_head_errors_are_reported_as_failed_file(self):
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root) / "calexp-test.fits"
            dest.write_bytes(b"existing")
            opener = mock.Mock()
            opener.open.side_effect = http_error(503)
            self.assertTrue(self.download(opener, dest).startswith("FAIL"))
            self.assertEqual(dest.read_bytes(), b"existing")

    def test_truncated_file_resumes_from_saved_offset(self):
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root) / "meas-test.fits"
            opener = mock.Mock()
            opener.open.side_effect = [
                response(b"abc", headers={"Content-Length": "8", "ETag": '"v1"'}),
                response(b"defgh", status=206, headers={"Content-Range": "bytes 3-7/8", "ETag": '"v1"'}),
            ]
            result = self.download(opener, dest, content_length_func=lambda url: 8)
            self.assertTrue(result.startswith("OK"), result)
            self.assertEqual(dest.read_bytes(), b"abcdefgh")
            request = opener.open.call_args_list[1].args[0]
            self.assertEqual(request.get_header("Range"), "bytes=3-")
            self.assertEqual(request.get_header("If-range"), '"v1"')

    def test_failed_file_retains_partial_for_next_invocation(self):
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root) / "meas-test.fits"
            opener = mock.Mock()
            opener.open.return_value = response(b"abc", headers={"Content-Length": "8", "ETag": '"v1"'})
            self.assertTrue(self.download(opener, dest, retries=1, content_length_func=lambda url: 8).startswith("FAIL"))
            part = dest.with_suffix(".fits.part")
            self.assertEqual(part.read_bytes(), b"abc")
            self.assertTrue(downloader.partial_metadata_path(part).exists())
            self.assertFalse(dest.exists())
            next_opener = mock.Mock()
            next_opener.open.return_value = response(
                b"defgh", status=206, headers={"Content-Range": "bytes 3-7/8", "ETag": '"v1"'},
            )
            self.assertTrue(self.download(next_opener, dest, content_length_func=lambda url: 8).startswith("OK"))
            self.assertEqual(dest.read_bytes(), b"abcdefgh")
            self.assertFalse(part.exists())
            self.assertFalse(downloader.partial_metadata_path(part).exists())

    def test_ignored_range_replaces_partial_instead_of_appending(self):
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root) / "calexp-test.fits"
            self.seed_partial(dest)
            opener = mock.Mock()
            opener.open.return_value = response(b"ABCDEFGH", headers={"ETag": '"v2"'})
            self.assertTrue(self.download(opener, dest, content_length_func=lambda url: 8).startswith("OK"))
            self.assertEqual(dest.read_bytes(), b"ABCDEFGH")

    def test_invalid_content_range_or_changed_validator_discards_partial(self):
        for headers in [
            {"Content-Range": "bytes 4-7/8", "ETag": '"v1"'},
            {"Content-Range": "bytes 3-7/8", "ETag": '"v2"'},
            {"Content-Range": "bytes 3-8/9", "ETag": '"v1"'},
            {"ETag": '"v1"'},
        ]:
            with self.subTest(headers=headers), tempfile.TemporaryDirectory() as root:
                dest = Path(root) / "calexp-test.fits"
                part = self.seed_partial(dest)
                opener = mock.Mock()
                opener.open.return_value = response(b"defgh", status=206, headers=headers)
                result = self.download(opener, dest, retries=1, content_length_func=lambda url: 8)
                self.assertTrue(result.startswith("FAIL"), result)
                self.assertFalse(dest.exists())
                self.assertFalse(part.exists())
                self.assertFalse(downloader.partial_metadata_path(part).exists())

    def test_partial_without_strong_validator_restarts_safely(self):
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root) / "calexp-test.fits"
            self.seed_partial(dest, etag='W/"v1"')
            opener = mock.Mock()
            opener.open.return_value = response(b"abcdefgh")
            self.assertTrue(self.download(opener, dest, content_length_func=lambda url: 8).startswith("OK"))
            self.assertIsNone(opener.open.call_args.args[0].get_header("Range"))
            self.assertEqual(dest.read_bytes(), b"abcdefgh")

    def test_last_modified_can_validate_resume(self):
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root) / "calexp-test.fits"
            modified = "Thu, 26 Nov 2026 01:00:00 GMT"
            self.seed_partial(dest, etag=None, modified=modified)
            opener = mock.Mock()
            opener.open.return_value = response(
                b"defgh", status=206, headers={"Content-Range": "bytes 3-7/8", "Last-Modified": modified},
            )
            self.assertTrue(self.download(opener, dest, content_length_func=lambda url: 8).startswith("OK"))
            self.assertEqual(opener.open.call_args.args[0].get_header("If-range"), modified)

    def test_range_not_satisfiable_restarts_full_request(self):
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root) / "calexp-test.fits"
            self.seed_partial(dest, payload=b"abcdefgh")
            opener = mock.Mock()
            opener.open.side_effect = [http_error(416), response(b"ABCDEFGH")]
            self.assertTrue(self.download(opener, dest, content_length_func=lambda url: 8).startswith("OK"))
            self.assertEqual(dest.read_bytes(), b"ABCDEFGH")
            self.assertIsNone(opener.open.call_args_list[1].args[0].get_header("Range"))

    def test_incomplete_read_preserves_received_bytes(self):
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root) / "meas-test.fits"
            first = response(b"", headers={"Content-Length": "8", "ETag": '"v1"'})
            first.read = mock.Mock(side_effect=http.client.IncompleteRead(b"abc", 5))
            opener = mock.Mock()
            opener.open.side_effect = [
                first,
                response(b"defgh", status=206, headers={"Content-Range": "bytes 3-7/8", "ETag": '"v1"'}),
            ]
            self.assertTrue(self.download(opener, dest, content_length_func=lambda url: 8).startswith("OK"))
            self.assertEqual(dest.read_bytes(), b"abcdefgh")

    def test_resume_can_be_disabled(self):
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root) / "calexp-test.fits"
            opener = mock.Mock()
            opener.open.side_effect = [
                response(b"abc", headers={"Content-Length": "8", "ETag": '"v1"'}), response(b"abcdefgh"),
            ]
            self.assertTrue(self.download(opener, dest, resume=False, content_length_func=lambda url: 8).startswith("OK"))
            self.assertIsNone(opener.open.call_args_list[1].args[0].get_header("Range"))

    def test_real_http_disconnect_resumes_without_retransmitting_prefix(self):
        payload = bytes(range(256)) * 8192
        prefix_size = 1024 * 1024 + 123
        ranges = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_HEAD(self):
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()

            def do_GET(self):
                requested_range = self.headers.get("Range")
                ranges.append(requested_range)
                if requested_range is None:
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(payload)))
                    self.send_header("ETag", '"real-v1"')
                    self.end_headers()
                    self.wfile.write(payload[:prefix_size])
                    self.wfile.flush()
                    self.connection.shutdown(socket.SHUT_RDWR)
                    self.close_connection = True
                    return
                offset = int(requested_range.removeprefix("bytes=").removesuffix("-"))
                if self.headers.get("If-Range") != '"real-v1"':
                    self.send_error(400)
                    return
                self.send_response(206)
                self.send_header("Content-Length", str(len(payload) - offset))
                self.send_header("Content-Range", f"bytes {offset}-{len(payload) - 1}/{len(payload)}")
                self.send_header("ETag", '"real-v1"')
                self.end_headers()
                self.wfile.write(payload[offset:])

            def log_message(self, *args):
                pass

        with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}/calexp-test.fits"
                opener = downloader.urllib.request.build_opener(downloader.urllib.request.ProxyHandler({}))
                with tempfile.TemporaryDirectory() as root, contextlib.redirect_stderr(io.StringIO()):
                    dest = Path(root) / "calexp-test.fits"
                    task = downloader.DownloadTask(url, dest, "NB0816", "6,2")
                    result = self.download(opener, dest, task=task)
                    self.assertTrue(result.startswith("OK"), result)
                    self.assertEqual(dest.read_bytes(), payload)
                    self.assertEqual(ranges, [None, f"bytes={prefix_size}-"])
            finally:
                server.shutdown()
                thread.join(timeout=2)


class ProgressAccountingTests(unittest.TestCase):
    def test_retry_sizes_and_retained_bytes_are_not_counted_twice(self):
        progress = downloader.ProgressReporter(3, enabled=False)
        progress.enabled = True
        task = downloader.DownloadTask(DIRECTORY + "calexp.fits", Path("calexp.fits"), "NB0816", "6,2")
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            progress.add_total(task, 100)
            progress.add_total(task, 100)
            progress.update(task, 40)
            progress.set_saved(task, 0)
            progress.update(task, 100)
            progress.finish_file(task, force=True)
        self.assertEqual(progress.bytes_total, 100)
        self.assertEqual(progress.bytes_done, 100)
        self.assertEqual(progress.bytes_transferred, 140)
        self.assertIn("33.3%", stderr.getvalue())
        self.assertIn("ok 1 fail 0", stderr.getvalue())

    def test_resumed_bytes_are_not_counted_as_new_network_traffic(self):
        progress = downloader.ProgressReporter(1, enabled=False)
        progress.enabled = True
        task = downloader.DownloadTask(DIRECTORY + "calexp.fits", Path("calexp.fits"), "NB0816", "6,2")
        with contextlib.redirect_stderr(io.StringIO()):
            progress.set_saved(task, 60)
            progress.set_saved(task, 60)
            progress.update(task, 40)
        self.assertEqual(progress.bytes_done, 100)
        self.assertEqual(progress.bytes_transferred, 40)


class ParallelScanTests(unittest.TestCase):
    def run_main(self, scan, extra_args=(), patches=("0,0", "0,1", "0,2")):
        stdout, stderr = io.StringIO(), io.StringIO()
        with tempfile.TemporaryDirectory() as root:
            argv = [
                "download_hsc_coadds.py", "--data-root", root,
                "--bands", "NB0816", "--patches", *patches,
                "--scan-retries", "2", "--scan-delay", "0", "--no-progress", *extra_args,
            ]
            with (
                mock.patch.object(downloader.sys, "argv", argv),
                mock.patch.object(downloader, "build_opener", side_effect=lambda *a, **k: mock.Mock()) as factory,
                mock.patch.object(downloader, "discover_fits", side_effect=scan),
                mock.patch.object(downloader, "download_one", return_value="OK test") as download,
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr),
            ):
                status = downloader.main()
        return status, stdout.getvalue(), stderr.getvalue(), factory, download

    def test_scans_default_to_workers_and_use_independent_openers(self):
        barrier = threading.Barrier(2)
        openers = []

        def scan(opener, url, *args, **kwargs):
            openers.append(opener)
            barrier.wait(timeout=3)
            return [url + "calexp-test.fits"]

        status, stdout, _, _, _ = self.run_main(
            scan, ["--workers", "2", "--dry-run"], patches=("0,0", "0,1"),
        )
        self.assertEqual(status, 0)
        self.assertIn("with 2 worker(s)", stdout)
        self.assertIsNot(openers[0], openers[1])
        listed_urls = [line.split(" -> ")[0] for line in stdout.splitlines() if " -> " in line]
        self.assertIn("/0,0/", listed_urls[0])
        self.assertIn("/0,1/", listed_urls[1])

    def test_scan_workers_override_download_workers(self):
        def scan(opener, url, *args, **kwargs):
            return [url + "calexp-test.fits"]

        status, stdout, _, _, _ = self.run_main(
            scan, ["--workers", "8", "--scan-workers", "1", "--dry-run"],
        )
        self.assertEqual(status, 0)
        self.assertIn("with 1 worker(s)", stdout)

    def test_failed_and_missing_scans_do_not_discard_successful_downloads(self):
        def scan(opener, url, *args, **kwargs):
            if "/0,0/" in url:
                raise http.client.RemoteDisconnected("closed")
            if "/0,1/" in url:
                raise http_error(404)
            return [url + "calexp-test.fits"]

        status, stdout, stderr, _, download = self.run_main(scan, ["--workers", "3"])
        self.assertEqual(status, 1)
        self.assertIn("1 missing directory(s), 1 failed scan(s)", stdout)
        self.assertIn("RemoteDisconnected", stderr)
        self.assertEqual(download.call_count, 1)

    def test_missing_directory_alone_does_not_mark_successful_run_failed(self):
        def scan(opener, url, *args, **kwargs):
            if "/0,0/" in url:
                raise http_error(404)
            return [url + "calexp-test.fits"]

        status, _, stderr, _, download = self.run_main(scan, ["--workers", "2"])
        self.assertEqual(status, 0)
        self.assertIn("SKIP missing directory", stderr)
        self.assertEqual(download.call_count, 2)

    def test_dry_run_reports_incomplete_scanning(self):
        def scan(opener, url, *args, **kwargs):
            if "/0,0/" in url:
                raise http_error(401)
            return [url + "calexp-test.fits"]

        status, _, _, _, download = self.run_main(scan, ["--dry-run"])
        self.assertEqual(status, 1)
        download.assert_not_called()

    def test_serial_recovery_retries_only_transiently_failed_directories(self):
        for make_error in [
            lambda: urllib.error.URLError(ssl.SSLEOFError(8, "unexpected EOF")),
            lambda: http_error(503),
        ]:
            with self.subTest(error=type(make_error()).__name__):
                calls = {}
                recovery_threads = []

                def scan(opener, url, *args, **kwargs):
                    calls[url] = calls.get(url, 0) + 1
                    if "/0,0/" in url:
                        if calls[url] <= 2:
                            raise make_error()
                        recovery_threads.append(threading.current_thread().name)
                    return [url + "calexp-test.fits"]

                status, stdout, stderr, _, download = self.run_main(scan, ["--workers", "3"])
                self.assertEqual(status, 0)
                self.assertIn("Retrying 1 directory(s) serially", stdout)
                self.assertIn("0 failed scan(s)", stdout)
                self.assertNotIn("ERROR", stderr)
                self.assertEqual(sorted(calls.values()), [1, 1, 3])
                self.assertEqual(recovery_threads, ["hsc-scan-recovery_0"])
                self.assertEqual(download.call_count, 3)

    def test_serial_recovery_can_be_disabled(self):
        calls = []

        def scan(opener, url, *args, **kwargs):
            calls.append(url)
            if "/0,0/" in url:
                raise urllib.error.URLError(ssl.SSLEOFError(8, "unexpected EOF"))
            return [url + "calexp-test.fits"]

        status, stdout, stderr, _, download = self.run_main(scan, ["--scan-recovery-rounds", "0"])
        self.assertEqual(status, 1)
        self.assertNotIn("Retrying", stdout)
        self.assertIn("exhausted 2 scan attempt(s)", stderr)
        self.assertEqual(sum("/0,0/" in url for url in calls), 2)
        self.assertEqual(download.call_count, 2)

    def test_serial_recovery_remains_bounded(self):
        calls = []

        def scan(opener, url, *args, **kwargs):
            calls.append(url)
            raise urllib.error.URLError(ssl.SSLEOFError(8, "unexpected EOF"))

        status, stdout, stderr, _, download = self.run_main(scan, patches=("0,0",))
        self.assertEqual(status, 1)
        self.assertIn("1 failed scan(s)", stdout)
        self.assertIn("exhausted 4 scan attempt(s)", stderr)
        self.assertEqual(len(calls), 4)
        download.assert_not_called()

    def test_authentication_errors_are_not_queued_for_recovery(self):
        calls = []

        def scan(opener, url, *args, **kwargs):
            calls.append(url)
            raise http_error(401)

        status, stdout, stderr, _, _ = self.run_main(scan, patches=("0,0",))
        self.assertEqual(status, 1)
        self.assertNotIn("Retrying", stdout)
        self.assertIn("HTTP 401", stderr)
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
