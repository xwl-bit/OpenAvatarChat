import sys
import socket
import traceback

HOST = "127.0.0.1"
PORT = 8282


def ensure_port_available(host, port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError as exc:
            print(
                f"OpenAvatarChat appears to already be running on {host}:{port}. "
                "Run scripts\\stop_openavatar_process_tree.ps1 first, then start again.",
                file=sys.stderr,
            )
            raise SystemExit(2) from exc


ensure_port_available(HOST, PORT)

for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

try:
    from dotenv import load_dotenv
    load_dotenv(".env", override=True)
except Exception:
    pass

sys.path.insert(0, "src")
sys.argv = [
    "src/demo.py",
    "--host",
    HOST,
    "--port",
    str(PORT),
    "--config",
    "config/chat_with_openai_compatible_bailian_cosyvoice_duplex.yaml",
]

import demo


if __name__ == "__main__":
    try:
        demo.main()
    except BaseException:
        traceback.print_exc()
        raise
