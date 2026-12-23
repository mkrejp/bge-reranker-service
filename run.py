"""Entry point: serves app:app on a dual-stack socket for Railway."""
import os
import socket

import uvicorn


def main() -> None:
    """Listen on a dual-stack IPv6 socket so Railway's IPv6 healthcheck can connect."""
    port = int(os.environ.get("PORT", "8080"))
    sock = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
    sock.bind(("::", port))
    sock.listen(128)
    uvicorn.run("app:app", fd=sock.fileno(), access_log=False, lifespan="on")


if __name__ == "__main__":
    main()
